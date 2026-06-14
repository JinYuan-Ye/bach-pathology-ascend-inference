#!/usr/bin/env python3
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from wsi_common import (
    CLASS_NAMES,
    FeatureMLP,
    auto_find_uni_weights,
    build_transform,
    load_uni_model,
    resolve_device,
)


class ManifestDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, image_root: Path, transform) -> None:
        self.frame = frame.reset_index(drop=True)
        self.image_root = image_root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        path = self.image_root / row["patch_path"]
        image = Image.open(path).convert("RGB")
        x = self.transform(image)
        return x, idx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer patch probabilities using UNI + trained patch classifier")
    parser.add_argument("--manifest-path", required=True)
    parser.add_argument("--classifier-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--weights-path", default="")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--only-labeled", action="store_true", default=False)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(args.manifest_path)
    frame = pd.read_csv(manifest_path)
    if args.only_labeled and "label" in frame.columns:
        frame = frame[frame["label"].isin(CLASS_NAMES)].copy()

    if frame.empty:
        raise RuntimeError("No rows found for inference")

    image_root = manifest_path.parent

    checkpoint = torch.load(args.classifier_path, map_location="cpu")
    hidden_dim = int(checkpoint.get("hidden_dim", checkpoint.get("config", {}).get("hidden_dim", 256)))
    dropout = float(checkpoint.get("dropout", checkpoint.get("config", {}).get("dropout", 0.3)))
    feature_dim = int(checkpoint.get("feature_dim", 1024))

    device = resolve_device(args.device)
    weights_path = Path(args.weights_path) if args.weights_path else auto_find_uni_weights()

    uni = load_uni_model(weights_path=weights_path, device=device)
    classifier = FeatureMLP(feature_dim, hidden_dim, len(CLASS_NAMES), dropout)
    classifier.load_state_dict(checkpoint["state_dict"])
    classifier.to(device).eval()

    scaler_mean = torch.tensor(checkpoint['scaler_mean'], dtype=torch.float32, device=device)
    scaler_scale = torch.tensor(checkpoint['scaler_scale'], dtype=torch.float32, device=device)

    transform = build_transform()
    dataset = ManifestDataset(frame=frame, image_root=image_root, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    rows: List[Dict[str, object]] = []
    total_model_sec = 0.0
    start_total = time.time()

    with torch.inference_mode():
        for images, idxs in loader:
            images = images.to(device, non_blocking=True)
            batch_start = time.time()
            embeddings = uni(images)
            normalized = (embeddings - scaler_mean) / scaler_scale
            logits = classifier(normalized)
            probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
            batch_sec = time.time() - batch_start
            total_model_sec += batch_sec
            per_patch_ms = (batch_sec / max(1, len(idxs))) * 1000.0

            for local_i, frame_idx in enumerate(idxs.tolist()):
                item = frame.iloc[frame_idx]
                pred_idx = int(np.argmax(probs[local_i]))
                row = {
                    "slide_id": item.get("slide_id", ""),
                    "patch_path": item["patch_path"],
                    "x_level": item.get("x_level", ""),
                    "y_level": item.get("y_level", ""),
                    "true_label": item.get("label", ""),
                    "predicted_label": CLASS_NAMES[pred_idx],
                    "model_latency_ms_per_patch": per_patch_ms,
                }
                for cidx, cname in enumerate(CLASS_NAMES):
                    row[f"prob_{cname}"] = float(probs[local_i, cidx])
                rows.append(row)

    total_sec = time.time() - start_total
    pred_path = output_dir / "patch_predictions.csv"
    pd.DataFrame(rows).to_csv(pred_path, index=False)

    summary = {
        "num_patches": int(len(rows)),
        "batch_size": args.batch_size,
        "device": str(device),
        "weights_path": str(weights_path),
        "classifier_path": str(Path(args.classifier_path)),
        "total_end_to_end_sec": total_sec,
        "avg_end_to_end_ms_per_patch": (total_sec / max(1, len(rows))) * 1000.0,
        "total_model_sec": total_model_sec,
        "avg_model_ms_per_patch": (total_model_sec / max(1, len(rows))) * 1000.0,
    }
    summary_path = output_dir / "patch_infer_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"Saved predictions: {pred_path}")


if __name__ == "__main__":
    main()
