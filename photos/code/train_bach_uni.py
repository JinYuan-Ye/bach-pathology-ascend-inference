import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

MPL_CONFIG_DIR = Path(__file__).resolve().parent / ".matplotlib"
MPL_CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms
from tqdm import tqdm


CLASS_NAMES = ["Benign", "InSitu", "Invasive", "Normal"]
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
plt = None


def _lazy_import_matplotlib():
    global plt
    if plt is not None:
        return plt
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as _plt

        plt = _plt
    except Exception:
        plt = False
    return plt


@dataclass
class RunConfig:
    data_root: str
    csv_path: str
    weights_path: str
    output_dir: str
    batch_size: int = 8
    feature_batch_size: int = 8
    num_workers: int = 0
    epochs: int = 40
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    hidden_dim: int = 256
    dropout: float = 0.3
    train_size: float = 0.7
    val_size: float = 0.15
    test_size: float = 0.15
    random_seed: int = 42
    device: str = "cuda"
    force_reextract: bool = False


class BACHImageDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform: transforms.Compose) -> None:
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, str]:
        row = self.frame.iloc[index]
        image = Image.open(row["path"]).convert("RGB")
        tensor = self.transform(image)
        return tensor, int(row["label_index"]), row["filename"]


class FeatureMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser(description="UNI feature extraction + BACH 4-class classification")
    parser.add_argument("--data-root", default="")
    parser.add_argument("--csv-path", default="")
    parser.add_argument("--weights-path", default=str(DEFAULT_MODEL_DIR / "pytorch_model.bin"))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR / "bach_uni_run"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--feature-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--train-size", type=float, default=0.7)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force-reextract", action="store_true")
    args = parser.parse_args()
    config = RunConfig(**vars(args))
    if not np.isclose(config.train_size + config.val_size + config.test_size, 1.0):
        raise ValueError("train/val/test sizes must sum to 1.0")
    return config


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested_device: str) -> torch.device:
    if requested_device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested_device != "cuda":
        return torch.device(requested_device)
    return torch.device("cpu")


def build_metadata(data_root: Path, csv_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path, header=None, names=["filename", "label"])
    frame["label"] = frame["label"].astype(str)
    invalid_labels = sorted(set(frame["label"]) - set(CLASS_NAMES))
    if invalid_labels:
        raise ValueError(f"Unexpected labels in CSV: {invalid_labels}")
    frame["path"] = frame.apply(lambda row: data_root / row["label"] / row["filename"], axis=1)
    missing_files = [str(path) for path in frame["path"] if not path.exists()]
    if missing_files:
        raise FileNotFoundError(f"Missing image files: {missing_files[:5]}")
    frame["label_index"] = frame["label"].map(CLASS_TO_INDEX)
    return frame


def stratified_split(frame: pd.DataFrame, config: RunConfig) -> Dict[str, pd.DataFrame]:
    train_frame, temp_frame = train_test_split(
        frame,
        train_size=config.train_size,
        stratify=frame["label_index"],
        random_state=config.random_seed,
    )
    relative_val = config.val_size / (config.val_size + config.test_size)
    val_frame, test_frame = train_test_split(
        temp_frame,
        train_size=relative_val,
        stratify=temp_frame["label_index"],
        random_state=config.random_seed,
    )
    return {
        "train": train_frame.sort_values("filename").reset_index(drop=True),
        "val": val_frame.sort_values("filename").reset_index(drop=True),
        "test": test_frame.sort_values("filename").reset_index(drop=True),
    }


def build_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def load_uni_model(weights_path: Path, device: torch.device) -> nn.Module:
    model = timm.create_model(
        "vit_large_patch16_224",
        img_size=224,
        patch_size=16,
        init_values=1e-5,
        num_classes=0,
        dynamic_img_size=True,
    )
    state_dict = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def ensure_dirs(output_dir: Path) -> Dict[str, Path]:
    directories = {
        "root": output_dir,
        "features": output_dir / "features",
        "metrics": output_dir / "metrics",
        "figures": output_dir / "figures",
        "checkpoints": output_dir / "checkpoints",
        "splits": output_dir / "splits",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    return directories


def save_split_manifests(splits: Dict[str, pd.DataFrame], split_dir: Path) -> None:
    for split_name, frame in splits.items():
        frame[["filename", "label", "path"]].to_csv(split_dir / f"{split_name}.csv", index=False)


def extract_features_for_split(
    split_name: str,
    frame: pd.DataFrame,
    model: nn.Module,
    transform: transforms.Compose,
    device: torch.device,
    config: RunConfig,
    features_dir: Path,
) -> Dict[str, np.ndarray]:
    cache_path = features_dir / f"{split_name}_features.npz"
    if cache_path.exists() and not config.force_reextract:
        data = np.load(cache_path, allow_pickle=True)
        return {key: data[key] for key in data.files}

    dataset = BACHImageDataset(frame=frame, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=config.feature_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
    )

    features: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    filenames: List[str] = []

    autocast_enabled = device.type == "cuda"
    with torch.inference_mode():
        progress = tqdm(loader, desc=f"Extracting {split_name}", leave=False)
        for images, batch_labels, batch_filenames in progress:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=autocast_enabled):
                embeddings = model(images)
            features.append(embeddings.detach().cpu().numpy().astype(np.float32))
            labels.append(batch_labels.numpy().astype(np.int64))
            filenames.extend(batch_filenames)

    arrays = {
        "features": np.concatenate(features, axis=0),
        "labels": np.concatenate(labels, axis=0),
        "filenames": np.array(filenames),
    }
    np.savez(cache_path, **arrays)
    return arrays


def make_tensor_loader(
    features: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    tensor_x = torch.tensor(features, dtype=torch.float32)
    tensor_y = torch.tensor(labels, dtype=torch.long)
    dataset = TensorDataset(tensor_x, tensor_y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    model.eval()
    total_loss = 0.0
    logits_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []

    with torch.inference_mode():
        for features, labels in loader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(features)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            logits_list.append(logits.detach().cpu().numpy())
            labels_list.append(labels.detach().cpu().numpy())

    logits = np.concatenate(logits_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    probabilities = torch.softmax(torch.tensor(logits), dim=1).numpy()
    predictions = np.argmax(probabilities, axis=1)
    average_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(labels, predictions)
    return {
        "loss": np.array([average_loss], dtype=np.float32),
        "accuracy": np.array([accuracy], dtype=np.float32),
        "labels": labels,
        "predictions": predictions,
        "probabilities": probabilities,
        "logits": logits,
    }


def train_classifier(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    config: RunConfig,
    device: torch.device,
    checkpoint_dir: Path,
) -> Tuple[nn.Module, StandardScaler, Dict[str, List[float]]]:
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_features)
    val_scaled = scaler.transform(val_features)

    train_loader = make_tensor_loader(train_scaled, train_labels, config.batch_size, shuffle=True)
    val_loader = make_tensor_loader(val_scaled, val_labels, config.batch_size, shuffle=False)

    model = FeatureMLP(
        input_dim=train_scaled.shape[1],
        hidden_dim=config.hidden_dim,
        num_classes=len(CLASS_NAMES),
        dropout=config.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_acc = -1.0
    best_state: Dict[str, torch.Tensor] = {}

    for epoch in range(config.epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.epochs}", leave=False)
        for features, labels in progress:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total
        val_metrics = evaluate_classifier(model, val_loader, criterion, device)
        val_loss = float(val_metrics["loss"][0])
        val_acc = float(val_metrics["accuracy"][0])

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    if not best_state:
        raise RuntimeError("Training did not produce a checkpoint.")

    checkpoint_path = checkpoint_dir / "best_classifier.pt"
    torch.save(
        {
            "state_dict": best_state,
            "config": asdict(config),
            "class_names": CLASS_NAMES,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
        },
        checkpoint_path,
    )

    model.load_state_dict(best_state)
    return model, scaler, history


def summarize_metrics(labels: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray) -> Dict[str, object]:
    report = classification_report(
        labels,
        predictions,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "weighted_precision": float(report["weighted avg"]["precision"]),
        "weighted_recall": float(report["weighted avg"]["recall"]),
        "roc_auc_ovr_macro": float(roc_auc_score(labels, probabilities, multi_class="ovr", average="macro")),
    }

    binary_labels = label_binarize(labels, classes=list(range(len(CLASS_NAMES))))
    metrics["average_precision_macro"] = float(average_precision_score(binary_labels, probabilities, average="macro"))
    return {"summary": metrics, "report": report}


def save_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    metric_dir: Path,
) -> None:
    metrics = summarize_metrics(labels, predictions, probabilities)
    confusion = confusion_matrix(labels, predictions, labels=list(range(len(CLASS_NAMES))))

    with open(metric_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics["summary"], handle, indent=2)

    report_frame = pd.DataFrame(metrics["report"]).transpose()
    report_frame.to_csv(metric_dir / "classification_report.csv", index=True)

    confusion_frame = pd.DataFrame(confusion, index=CLASS_NAMES, columns=CLASS_NAMES)
    confusion_frame.to_csv(metric_dir / "confusion_matrix.csv", index=True)

    predictions_frame = pd.DataFrame(
        {
            "true_label": [CLASS_NAMES[index] for index in labels],
            "predicted_label": [CLASS_NAMES[index] for index in predictions],
            **{f"prob_{name}": probabilities[:, index] for index, name in enumerate(CLASS_NAMES)},
        }
    )
    predictions_frame.to_csv(metric_dir / "test_predictions.csv", index=False)


def plot_training_curves(history: Dict[str, List[float]], figure_dir: Path) -> None:
    plotter = _lazy_import_matplotlib()
    if plotter is False:
        return
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plotter.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss")
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train Accuracy")
    axes[1].plot(epochs, history["val_acc"], label="Val Accuracy")
    axes[1].set_title("Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(figure_dir / "training_curves.png", dpi=200)
    plotter.close(fig)


def save_history(history: Dict[str, List[float]], output_dir: Path) -> None:
    with open(output_dir / "training_history.json", "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)


def plot_confusion(labels: np.ndarray, predictions: np.ndarray, figure_dir: Path) -> None:
    plotter = _lazy_import_matplotlib()
    if plotter is False:
        return
    matrix = confusion_matrix(labels, predictions, labels=list(range(len(CLASS_NAMES))))
    fig, ax = plotter.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_title("Confusion Matrix")
    ax.set_xticks(np.arange(len(CLASS_NAMES)))
    ax.set_yticks(np.arange(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    threshold = matrix.max() / 2.0 if matrix.max() > 0 else 0.0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                int(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(figure_dir / "confusion_matrix.png", dpi=200)
    plotter.close(fig)


def plot_roc_pr_curves(labels: np.ndarray, probabilities: np.ndarray, figure_dir: Path) -> None:
    plotter = _lazy_import_matplotlib()
    if plotter is False:
        return
    binary_labels = label_binarize(labels, classes=list(range(len(CLASS_NAMES))))

    roc_fig, roc_ax = plotter.subplots(figsize=(7, 5))
    pr_fig, pr_ax = plotter.subplots(figsize=(7, 5))

    for class_index, class_name in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(binary_labels[:, class_index], probabilities[:, class_index])
        precision, recall, _ = precision_recall_curve(binary_labels[:, class_index], probabilities[:, class_index])
        auc_value = roc_auc_score(binary_labels[:, class_index], probabilities[:, class_index])
        ap_value = average_precision_score(binary_labels[:, class_index], probabilities[:, class_index])

        roc_ax.plot(fpr, tpr, label=f"{class_name} AUC={auc_value:.3f}")
        pr_ax.plot(recall, precision, label=f"{class_name} AP={ap_value:.3f}")

    roc_ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    roc_ax.set_title("One-vs-Rest ROC Curves")
    roc_ax.set_xlabel("False Positive Rate")
    roc_ax.set_ylabel("True Positive Rate")
    roc_ax.legend()

    pr_ax.set_title("One-vs-Rest Precision-Recall Curves")
    pr_ax.set_xlabel("Recall")
    pr_ax.set_ylabel("Precision")
    pr_ax.legend()

    roc_fig.tight_layout()
    roc_fig.savefig(figure_dir / "roc_curves.png", dpi=200)
    plotter.close(roc_fig)

    pr_fig.tight_layout()
    pr_fig.savefig(figure_dir / "pr_curves.png", dpi=200)
    plotter.close(pr_fig)


def main() -> None:
    config = parse_args()
    set_seed(config.random_seed)
    device = resolve_device(config.device)

    data_root = Path(config.data_root)
    csv_path = Path(config.csv_path)
    weights_path = Path(config.weights_path)
    output_dir = Path(config.output_dir)

    if not data_root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    directories = ensure_dirs(output_dir)
    with open(directories["root"] / "run_config.json", "w", encoding="utf-8") as handle:
        json.dump(asdict(config), handle, indent=2)

    metadata = build_metadata(data_root=data_root, csv_path=csv_path)
    splits = stratified_split(metadata, config)
    save_split_manifests(splits, directories["splits"])

    transform = build_transform()
    feature_extractor = load_uni_model(weights_path=weights_path, device=device)

    split_arrays = {}
    for split_name, frame in splits.items():
        split_arrays[split_name] = extract_features_for_split(
            split_name=split_name,
            frame=frame,
            model=feature_extractor,
            transform=transform,
            device=device,
            config=config,
            features_dir=directories["features"],
        )

    classifier, scaler, history = train_classifier(
        train_features=split_arrays["train"]["features"],
        train_labels=split_arrays["train"]["labels"],
        val_features=split_arrays["val"]["features"],
        val_labels=split_arrays["val"]["labels"],
        config=config,
        device=device,
        checkpoint_dir=directories["checkpoints"],
    )

    test_scaled = scaler.transform(split_arrays["test"]["features"])
    test_loader = make_tensor_loader(
        test_scaled,
        split_arrays["test"]["labels"],
        batch_size=config.batch_size,
        shuffle=False,
    )
    criterion = nn.CrossEntropyLoss()
    test_outputs = evaluate_classifier(classifier, test_loader, criterion, device)

    save_metrics(
        labels=test_outputs["labels"],
        predictions=test_outputs["predictions"],
        probabilities=test_outputs["probabilities"],
        metric_dir=directories["metrics"],
    )
    save_history(history=history, output_dir=directories["metrics"])
    plot_training_curves(history=history, figure_dir=directories["figures"])
    plot_confusion(
        labels=test_outputs["labels"],
        predictions=test_outputs["predictions"],
        figure_dir=directories["figures"],
    )
    plot_roc_pr_curves(
        labels=test_outputs["labels"],
        probabilities=test_outputs["probabilities"],
        figure_dir=directories["figures"],
    )

    summary = summarize_metrics(
        labels=test_outputs["labels"],
        predictions=test_outputs["predictions"],
        probabilities=test_outputs["probabilities"],
    )["summary"]
    print(json.dumps(summary, indent=2))
    print(f"Finished. Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
