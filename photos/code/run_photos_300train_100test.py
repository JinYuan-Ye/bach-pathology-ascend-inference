from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from tqdm import tqdm

from train_bach_uni import (
    CLASS_NAMES,
    FeatureMLP,
    build_metadata,
    build_transform,
    evaluate_classifier,
    extract_features_for_split,
    load_uni_model,
    make_tensor_loader,
    resolve_device,
    save_history,
    save_metrics,
    set_seed,
)


@dataclass
class SplitConfig:
    data_root: str
    csv_path: str
    weights_path: str
    output_dir: str
    batch_size: int = 32
    feature_batch_size: int = 8
    num_workers: int = 0
    epochs: int = 50
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    hidden_dim: int = 256
    dropout: float = 0.3
    random_seed: int = 42
    device: str = "cpu"
    force_reextract: bool = False


def parse_args() -> SplitConfig:
    parser = argparse.ArgumentParser(description="Train/eval Photos task with stratified 300 train / 100 test split")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--csv-path", required=True)
    parser.add_argument("--weights-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--feature-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force-reextract", action="store_true")
    return SplitConfig(**vars(parser.parse_args()))


def ensure_dirs(output_dir: Path) -> Dict[str, Path]:
    paths = {
        "root": output_dir,
        "features": output_dir / "features",
        "metrics": output_dir / "metrics",
        "checkpoints": output_dir / "checkpoints",
        "splits": output_dir / "splits",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def fixed_300_100_split(frame: pd.DataFrame, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_frame, test_frame = train_test_split(
        frame,
        train_size=300,
        test_size=100,
        stratify=frame["label_index"],
        random_state=seed,
    )
    return (
        train_frame.sort_values("filename").reset_index(drop=True),
        test_frame.sort_values("filename").reset_index(drop=True),
    )


def train_classifier(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    config: SplitConfig,
    device: torch.device,
) -> Tuple[nn.Module, StandardScaler, Dict[str, List[float]]]:
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_features)
    test_scaled = scaler.transform(test_features)

    train_loader = make_tensor_loader(train_scaled, train_labels, batch_size=config.batch_size, shuffle=True)
    test_loader = make_tensor_loader(test_scaled, test_labels, batch_size=config.batch_size, shuffle=False)

    model = FeatureMLP(
        input_dim=train_scaled.shape[1],
        hidden_dim=config.hidden_dim,
        num_classes=len(CLASS_NAMES),
        dropout=config.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
    }

    best_test_acc = -1.0
    best_state: Dict[str, torch.Tensor] = {}

    for epoch in range(config.epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.epochs}", leave=False)
        for batch_features, batch_labels in progress:
            batch_features = batch_features.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_features)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * batch_labels.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == batch_labels).sum().item())
            total += int(batch_labels.size(0))

        train_loss = running_loss / total
        train_acc = correct / total
        test_outputs = evaluate_classifier(model, test_loader, criterion, device)
        test_loss = float(test_outputs["loss"][0])
        test_acc = float(test_outputs["accuracy"][0])

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if not best_state:
        raise RuntimeError("Training did not produce a checkpoint")

    model.load_state_dict(best_state)
    return model, scaler, history


def save_checkpoint(
    model: nn.Module,
    scaler: StandardScaler,
    config: SplitConfig,
    checkpoint_dir: Path,
    feature_dim: int,
) -> Path:
    path = checkpoint_dir / "best_classifier.pt"
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": asdict(config),
            "class_names": CLASS_NAMES,
            "feature_dim": feature_dim,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
        },
        path,
    )
    return path


def main() -> None:
    config = parse_args()
    set_seed(config.random_seed)
    device = resolve_device(config.device)

    data_root = Path(config.data_root)
    csv_path = Path(config.csv_path)
    weights_path = Path(config.weights_path)
    output_dir = Path(config.output_dir)

    dirs = ensure_dirs(output_dir)
    (dirs["root"] / "run_config.json").write_text(
        json.dumps(asdict(config), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    metadata = build_metadata(data_root, csv_path)
    train_frame, test_frame = fixed_300_100_split(metadata, config.random_seed)
    train_frame.to_csv(dirs["splits"] / "train_300.csv", index=False)
    test_frame.to_csv(dirs["splits"] / "test_100.csv", index=False)

    transform = build_transform()
    feature_extractor = load_uni_model(weights_path=weights_path, device=device)

    train_data = extract_features_for_split(
        split_name="train_300",
        frame=train_frame,
        model=feature_extractor,
        transform=transform,
        device=device,
        config=config,
        features_dir=dirs["features"],
    )
    test_data = extract_features_for_split(
        split_name="test_100",
        frame=test_frame,
        model=feature_extractor,
        transform=transform,
        device=device,
        config=config,
        features_dir=dirs["features"],
    )

    model, scaler, history = train_classifier(
        train_features=train_data["features"],
        train_labels=train_data["labels"],
        test_features=test_data["features"],
        test_labels=test_data["labels"],
        config=config,
        device=device,
    )

    checkpoint_path = save_checkpoint(
        model=model,
        scaler=scaler,
        config=config,
        checkpoint_dir=dirs["checkpoints"],
        feature_dim=int(train_data["features"].shape[1]),
    )

    criterion = nn.CrossEntropyLoss()
    test_scaled = scaler.transform(test_data["features"])
    test_loader = make_tensor_loader(test_scaled, test_data["labels"], batch_size=config.batch_size, shuffle=False)
    outputs = evaluate_classifier(model, test_loader, criterion, device)
    save_metrics(
        labels=outputs["labels"],
        predictions=outputs["predictions"],
        probabilities=outputs["probabilities"],
        metric_dir=dirs["metrics"],
    )
    save_history(history, dirs["metrics"])

    summary = {
        "split": {"train": 300, "test": 100},
        "metrics": json.loads((dirs["metrics"] / "metrics.json").read_text(encoding="utf-8")),
        "checkpoint_path": str(checkpoint_path),
    }
    (dirs["root"] / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
