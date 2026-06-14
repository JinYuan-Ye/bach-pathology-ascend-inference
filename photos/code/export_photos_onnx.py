from __future__ import annotations

import json
from pathlib import Path

import timm
import torch
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_CLASSIFIER_PATH = DEFAULT_MODEL_DIR / "best_classifier.pt"
DEFAULT_UNI_WEIGHTS_PATH = DEFAULT_MODEL_DIR / "pytorch_model.bin"
LEGACY_UNI_WEIGHTS_PATH = DEFAULT_UNI_WEIGHTS_PATH
DEFAULT_OUTPUT_DIR = DEFAULT_MODEL_DIR / "onnx"
CLASS_NAMES = ["Benign", "InSitu", "Invasive", "Normal"]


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


class PhotosUNIJointModel(nn.Module):
    def __init__(
        self,
        uni_model: nn.Module,
        classifier: nn.Module,
        scaler_mean: torch.Tensor,
        scaler_scale: torch.Tensor,
    ) -> None:
        super().__init__()
        self.uni_model = uni_model
        self.classifier = classifier
        self.register_buffer("scaler_mean", scaler_mean.view(1, -1))
        self.register_buffer("scaler_scale", scaler_scale.view(1, -1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.uni_model(images)
        normalized_features = (features - self.scaler_mean) / self.scaler_scale
        logits = self.classifier(normalized_features)
        probabilities = torch.softmax(logits, dim=1)
        return probabilities


def load_uni_model(weights_path: Path) -> nn.Module:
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
    model.eval()
    return model


def main() -> None:
    classifier_checkpoint = torch.load(DEFAULT_CLASSIFIER_PATH, map_location="cpu")
    output_dir = DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_weights_paths = [
        Path(classifier_checkpoint.get("weights_path", "")),
        DEFAULT_UNI_WEIGHTS_PATH,
        LEGACY_UNI_WEIGHTS_PATH,
    ]
    weights_path = next((path for path in candidate_weights_paths if str(path) and path.is_file()), None)
    if weights_path is None:
        raise FileNotFoundError("Cannot find UNI weights for Photos ONNX export.")

    uni_model = load_uni_model(weights_path)
    config = classifier_checkpoint["config"]
    classifier = FeatureMLP(
        input_dim=int(classifier_checkpoint["feature_dim"]),
        hidden_dim=int(config["hidden_dim"]),
        num_classes=len(CLASS_NAMES),
        dropout=float(config["dropout"]),
    )
    classifier.load_state_dict(classifier_checkpoint["state_dict"])
    classifier.eval()

    model = PhotosUNIJointModel(
        uni_model=uni_model,
        classifier=classifier,
        scaler_mean=torch.tensor(classifier_checkpoint["scaler_mean"], dtype=torch.float32),
        scaler_scale=torch.tensor(classifier_checkpoint["scaler_scale"], dtype=torch.float32),
    ).eval()

    example_input = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    onnx_path = output_dir / "bach_photos_uni_mlp.onnx"

    torch.onnx.export(
        model,
        example_input,
        onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input_image"],
        output_names=["probabilities"],
    )

    metadata = {
        "task": "BACH Photos 4-class classification",
        "onnx_path": str(onnx_path),
        "input_name": "input_image",
        "input_shape": [1, 3, 224, 224],
        "input_dtype": "float32",
        "preprocess": {
            "resize": [224, 224],
            "normalize_mean": [0.485, 0.456, 0.406],
            "normalize_std": [0.229, 0.224, 0.225],
        },
        "output_name": "probabilities",
        "output_shape": [1, 4],
        "output_dtype": "float32",
        "class_names": CLASS_NAMES,
        "notes": "ONNX contains UNI backbone + scaler + MLP classifier head as a single joint model.",
        "weights_path": str(weights_path),
    }
    (output_dir / "bach_photos_uni_mlp_onnx_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(str(onnx_path))


if __name__ == "__main__":
    main()
