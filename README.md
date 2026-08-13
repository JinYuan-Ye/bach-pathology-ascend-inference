# BACH 病理图像四分类与 Ascend NPU 推理加速方案

本项目面向 BACH 乳腺病理图像分类任务，整理了两条已经完成训练、推理和 Ascend OM 部署适配的流水线：

- `photos/`：基于 BACH Photos 小图数据的四分类模型，支持 PyTorch 单图推理与 Ascend OM 单图推理。
- `wsi/`：基于 BACH WSI 的 patch 级分类与 WSI 级聚合方案，支持 PyTorch 推理与 Ascend OM/NPU 推理。

## 项目简介

本项目采用 UNI 风格 ViT 特征提取器作为病理图像基础模型，并分别针对 Photos 四分类任务和 WSI patch 四分类任务训练轻量分类头。在部署阶段，Photos 任务导出为 `UNI backbone + MLP classifier` 的联合 OM 模型；WSI 任务导出为 `UNI backbone + patch classifier` 的 OM 模型。对于 WSI 级预测，系统先对整张切片进行 patch 滑窗推理，再通过规则聚合器输出 WSI 级类别与置信度。

类别定义如下：

| 类别 | 含义 |
| --- | --- |
| `Normal` | 正常组织 |
| `Benign` | 良性病变 |
| `InSitu` | 原位癌 |
| `Invasive` | 浸润癌 |

## 目录结构

```text
.
├── docs/
│   ├── 01_文件清单与适配关系.md
│   └── 02_模型代码说明与自测结果.md
├── photos/
│   ├── code/
│       ├── train_bach_uni.py
│       ├── run_photos_300train_100test.py
│       ├── predict_single_bach_uni.py
│       ├── predict_single_bach_uni_om.py
│       ├── export_photos_onnx.py
│       └── requirements.txt
├── wsi/
│   ├── code/
│       ├── wsi_common.py
│       ├── extract_wsi_patches.py
│       ├── train_patch_classifier.py
│       ├── infer_patches.py
│       ├── infer_wsi_and_aggregate.py
│       ├── infer_wsi_and_aggregate_om.py
│       └── requirements_phase2.txt
└── README.md
```

## 模型文件说明

**由于模型权重文件体积过大，没有选择上传到本仓库中，可根据需要运行本仓库训练脚本得到模型权重文件**

### Photos 任务

Photos 任务的 PyTorch 推理链路为：

```text
input image -> UNI backbone -> MLP classifier -> 4-class probability
```

Photos 任务的 OM 推理链路为：

```text
input image -> bach_photos_uni_mlp.om -> 4-class probability
```

### WSI 任务


WSI 任务不是直接把整张 `.svs` 输入模型，而是：

```text
WSI -> sliding-window patches -> patch classifier -> patch probabilities -> WSI aggregation -> slide prediction
```

当前 WSI 级聚合采用 lesion-priority top-k 规则聚合：

1. 对每个类别分别选取该类别概率最高的 top-k patch。
2. 对 top-k patch 概率求均值，得到类别证据分数。
3. 对病变类别使用阈值和高置信 patch 数量做证据筛选。
4. 若病变证据不足，则回退到 mean probability pooling。

置信度采用可解释规则，由最终类别概率、类别间隔和局部证据共同构成，用于比赛中“自行设置置信度”的提交口径。

## 快速使用

### 1. Photos PyTorch 单图推理

```bash
cd photos/code
python predict_single_bach_uni.py --image_path /path/to/image.png
```

### 2. Photos OM/NPU 单图推理

```bash
cd photos/code
python predict_single_bach_uni_om.py --image_path /path/to/image.png
```

默认使用：

```text
photos/models/bach_photos_uni_mlp.om
```

### 3. WSI patch 数据构建

```bash
cd wsi/code
python extract_wsi_patches.py --wsi_dir /path/to/wsi --output_dir /path/to/patches
```

### 4. WSI patch 分类器训练

```bash
cd wsi/code
python train_patch_classifier.py --patch_dir /path/to/patches
```

训练输出对应：

```text
wsi/models/best_patch_classifier.pt
```

### 5. WSI PyTorch 推理与聚合

```bash
cd wsi/code
python infer_wsi_and_aggregate.py --wsi_path /path/to/slide.svs
```

### 6. WSI OM/NPU 推理与聚合

```bash
cd wsi/code
python infer_wsi_and_aggregate_om.py --wsi_path /path/to/slide.svs
```

默认使用：

```text
wsi/models/bach_wsi_patch_classifier.om
```

## Ascend 部署说明

当前仓库已经包含两个可部署 OM 模型：

| 任务 | OM 模型 |
| --- | --- |
| Photos 四分类 | `photos/models/bach_photos_uni_mlp.om` |
| WSI patch 四分类 | `wsi/models/bach_wsi_patch_classifier.om` |

运行环境建议：

- Ascend 910A/910B 或兼容 NPU 环境
- CANN/Ascend Toolkit 与 OM 编译环境保持一致或兼容
- Python 环境安装对应推理脚本所需依赖

注意：OM 模型通常和 CANN 版本、芯片型号、算子库版本强相关。如果在其他 CANN 版本中重新编译，建议使用与目标服务器一致的 `soc_version` 和 toolkit 版本。


## 文档

更多文件对应关系和自测说明见：

- `docs/01_文件清单与适配关系.md`
- `docs/02_模型代码说明与自测结果.md`