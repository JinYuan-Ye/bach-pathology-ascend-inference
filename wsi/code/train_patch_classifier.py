#!/usr/bin/env python3
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, TensorDataset, WeightedRandomSampler
from tqdm import tqdm

from wsi_common import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    FeatureMLP,
    SEVERITY,
    auto_find_uni_weights,
    build_transform,
    load_uni_model,
    resolve_device,
)


@dataclass
class TrainConfig:
    manifest_path: str
    output_dir: str
    weights_path: str
    feature_cache_dir: str
    batch_size: int = 32
    feature_batch_size: int = 16
    num_workers: int = 0
    epochs: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    hidden_dim: int = 256
    dropout: float = 0.3
    cv_folds: int = 5
    use_weighted_sampler: bool = True
    early_stop_patience: int = 5
    random_seed: int = 42
    device: str = "auto"
    force_reextract: bool = False


class PatchDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, image_root: Path, transform) -> None:
        self.frame = frame.reset_index(drop=True)
        self.image_root = image_root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        patch_path = self.image_root / str(row["patch_path"])
        image = Image.open(patch_path).convert("RGB")
        x = self.transform(image)
        y = int(row["label_index"])
        slide_id = str(row["slide_id"])
        return x, y, slide_id, str(patch_path)


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train UNI-frozen patch classifier with GroupKFold")
    parser.add_argument("--manifest-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--weights-path", default="")
    parser.add_argument("--feature-cache-dir", default="")

    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--feature-batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)

    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--use-weighted-sampler", action="store_true", default=True)
    parser.add_argument("--no-use-weighted-sampler", dest="use_weighted_sampler", action="store_false")
    parser.add_argument("--early-stop-patience", type=int, default=5)

    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--force-reextract", action="store_true", default=False)

    args = parser.parse_args()
    feature_cache_dir = args.feature_cache_dir or str(Path(args.output_dir) / "feature_cache")
    args.feature_cache_dir = feature_cache_dir
    return TrainConfig(**vars(args))


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_all_features(frame: pd.DataFrame, image_root: Path, model, transform, config: TrainConfig, device: torch.device):
    dataset = PatchDataset(frame=frame, image_root=image_root, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=config.feature_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
    )

    feats: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    slides: List[str] = []
    paths: List[str] = []

    with torch.inference_mode():
        for images, y, slide_ids, patch_paths in tqdm(loader, desc="Extract UNI features", leave=False):
            images = images.to(device, non_blocking=True)
            emb = model(images)
            feats.append(emb.detach().cpu().numpy().astype(np.float32))
            labels.append(y.numpy().astype(np.int64))
            slides.extend(slide_ids)
            paths.extend(patch_paths)

    return {
        "features": np.concatenate(feats, axis=0),
        "labels": np.concatenate(labels, axis=0),
        "slide_ids": np.array(slides),
        "patch_paths": np.array(paths),
    }


def load_or_build_feature_cache(frame: pd.DataFrame, image_root: Path, model, transform, config: TrainConfig, device: torch.device):
    cache_dir = Path(config.feature_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_npz = cache_dir / "features_cache.npz"
    cache_meta = cache_dir / "features_cache_meta.json"

    expected_meta = {
        "manifest_path": str(Path(config.manifest_path).resolve()),
        "manifest_mtime": Path(config.manifest_path).stat().st_mtime,
        "num_rows": int(len(frame)),
        "weights_path": str((Path(config.weights_path) if config.weights_path else auto_find_uni_weights()).resolve()),
        "feature_batch_size": config.feature_batch_size,
    }

    if cache_npz.exists() and cache_meta.exists() and not config.force_reextract:
        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        if all(meta.get(k) == v for k, v in expected_meta.items()):
            data = np.load(cache_npz, allow_pickle=True)
            return {k: data[k] for k in data.files}

    data = extract_all_features(frame=frame, image_root=image_root, model=model, transform=transform, config=config, device=device)
    np.savez(cache_npz, **data)
    cache_meta.write_text(json.dumps(expected_meta, indent=2), encoding="utf-8")
    return data


def to_loader(features: np.ndarray, labels: np.ndarray, batch_size: int, shuffle: bool = False, sampler=None) -> DataLoader:
    tx = torch.tensor(features, dtype=torch.float32)
    ty = torch.tensor(labels, dtype=torch.long)
    ds = TensorDataset(tx, ty)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle if sampler is None else False, sampler=sampler)


def compute_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    weights = np.zeros_like(counts, dtype=np.float32)
    non_zero = counts > 0
    if np.any(non_zero):
        weights[non_zero] = counts[non_zero].sum() / (counts[non_zero] * non_zero.sum())
    return torch.tensor(weights, dtype=torch.float32)


def evaluate_patch(model, loader: DataLoader, criterion, device: torch.device):
    model.eval()
    total_loss = 0.0
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += float(loss.item()) * y.size(0)
            all_logits.append(logits.detach().cpu().numpy())
            all_labels.append(y.detach().cpu().numpy())

    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    preds = np.argmax(probs, axis=1)
    return {
        "loss": total_loss / len(loader.dataset),
        "labels": labels,
        "preds": preds,
        "probs": probs,
    }


def aggregate_vote(probs: np.ndarray, preds: np.ndarray) -> str:
    if len(preds) == 0:
        return "Normal"
    counts = pd.Series(preds).value_counts()
    max_cnt = counts.max()
    tied = counts[counts == max_cnt].index.tolist()
    if len(tied) == 1:
        return CLASS_NAMES[int(tied[0])]
    mean_probs = probs.mean(axis=0)
    best = max(tied, key=lambda i: float(mean_probs[int(i)]))
    return CLASS_NAMES[int(best)]


def derive_slide_label_from_patches(label_indices: np.ndarray) -> str:
    labels = [CLASS_NAMES[int(i)] for i in label_indices.tolist()]
    if not labels:
        return "Normal"
    return max(labels, key=lambda name: SEVERITY[name])


def evaluate_wsi_from_patches(slide_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray) -> Dict[str, object]:
    frame = pd.DataFrame(
        {
            "slide_id": slide_ids,
            "y_true": y_true,
            "y_pred": y_pred,
            "idx": np.arange(len(y_true)),
        }
    )

    rows: List[Dict[str, object]] = []
    for slide_id, sub in frame.groupby("slide_id"):
        idxs = sub["idx"].to_numpy()
        true_indices = y_true[idxs]
        pred_indices = y_pred[idxs]
        prob_mat = probs[idxs]

        gt_label = derive_slide_label_from_patches(true_indices)
        pred_vote = aggregate_vote(prob_mat, pred_indices)
        pred_prob = CLASS_NAMES[int(np.argmax(prob_mat.mean(axis=0)))]

        rows.append(
            {
                "slide_id": slide_id,
                "gt_label": gt_label,
                "pred_vote": pred_vote,
                "pred_prob_avg": pred_prob,
                "num_patches": int(len(idxs)),
            }
        )

    wsi_df = pd.DataFrame(rows)
    if wsi_df.empty:
        return {"acc_vote": 0.0, "acc_prob_avg": 0.0, "wsi_predictions": wsi_df}

    y_gt = [CLASS_TO_INDEX[x] for x in wsi_df["gt_label"]]
    y_vote = [CLASS_TO_INDEX[x] for x in wsi_df["pred_vote"]]
    y_prob = [CLASS_TO_INDEX[x] for x in wsi_df["pred_prob_avg"]]
    return {
        "acc_vote": float(accuracy_score(y_gt, y_vote)),
        "acc_prob_avg": float(accuracy_score(y_gt, y_prob)),
        "wsi_predictions": wsi_df,
    }


def main() -> None:
    config = parse_args()
    set_seed(config.random_seed)
    torch.set_num_threads(8)

    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)

    with open(out / "train_config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(config), f, indent=2)

    manifest_path = Path(config.manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")

    frame = pd.read_csv(manifest_path)
    frame = frame[frame["label"].isin(CLASS_NAMES)].copy().reset_index(drop=True)
    if frame.empty:
        raise RuntimeError("No labeled patches found in manifest")
    if "patch_path" not in frame.columns:
        raise ValueError("manifest must contain patch_path")

    frame["label_index"] = frame["label"].map(CLASS_TO_INDEX).astype(int)
    image_root = manifest_path.parent

    unique_slides = sorted(frame["slide_id"].astype(str).unique().tolist())
    cv_folds = min(config.cv_folds, len(unique_slides))
    if cv_folds < 2:
        raise RuntimeError("Need at least 2 unique slides for GroupKFold")

    device = resolve_device(config.device)
    weights_path = Path(config.weights_path) if config.weights_path else auto_find_uni_weights()
    transform = build_transform()
    feature_extractor = load_uni_model(weights_path=weights_path, device=device)

    cache_data = load_or_build_feature_cache(
        frame=frame,
        image_root=image_root,
        model=feature_extractor,
        transform=transform,
        config=config,
        device=device,
    )

    features = cache_data["features"]
    labels = cache_data["labels"].astype(np.int64)
    slide_ids = cache_data["slide_ids"].astype(str)

    gkf = GroupKFold(n_splits=cv_folds)

    fold_patch_rows: List[Dict[str, object]] = []
    fold_wsi_rows: List[Dict[str, object]] = []
    best_fold_payload = None
    best_fold_macro_f1 = -1.0

    for fold_id, (tr_idx, va_idx) in enumerate(gkf.split(features, labels, groups=slide_ids), start=1):
        train_x = features[tr_idx]
        val_x = features[va_idx]
        train_y = labels[tr_idx]
        val_y = labels[va_idx]
        val_slides = sorted(set(slide_ids[va_idx].tolist()))

        scaler = StandardScaler()
        train_x = scaler.fit_transform(train_x)
        val_x = scaler.transform(val_x)

        class_weights = compute_class_weights(train_y, num_classes=len(CLASS_NAMES)).to(device)
        criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

        if config.use_weighted_sampler:
            counts = np.bincount(train_y, minlength=len(CLASS_NAMES)).astype(np.float32)
            sample_weights = np.array([1.0 / max(1.0, counts[label]) for label in train_y], dtype=np.float32)
            sampler = WeightedRandomSampler(torch.from_numpy(sample_weights), num_samples=len(sample_weights), replacement=True)
            train_loader = to_loader(train_x, train_y, config.batch_size, sampler=sampler)
        else:
            train_loader = to_loader(train_x, train_y, config.batch_size, shuffle=True)

        val_loader = to_loader(val_x, val_y, config.batch_size, shuffle=False)

        model = FeatureMLP(
            input_dim=train_x.shape[1],
            hidden_dim=config.hidden_dim,
            num_classes=len(CLASS_NAMES),
            dropout=config.dropout,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

        best_state = None
        best_val_macro = -1.0
        patience_count = 0

        for epoch in range(config.epochs):
            model.train()
            for x, y in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()

            val_out = evaluate_patch(model, val_loader, criterion, device)
            val_macro = float(f1_score(val_out["labels"], val_out["preds"], average="macro", zero_division=0))
            if val_macro > best_val_macro:
                best_val_macro = val_macro
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1
                if patience_count >= config.early_stop_patience:
                    break

        if best_state is None:
            raise RuntimeError(f"Fold {fold_id} failed to train")

        model.load_state_dict(best_state)
        val_out = evaluate_patch(model, val_loader, criterion, device)

        patch_acc = float(accuracy_score(val_out["labels"], val_out["preds"]))
        patch_macro = float(f1_score(val_out["labels"], val_out["preds"], average="macro", zero_division=0))

        wsi_eval = evaluate_wsi_from_patches(
            slide_ids=slide_ids[va_idx],
            y_true=val_out["labels"],
            y_pred=val_out["preds"],
            probs=val_out["probs"],
        )

        fold_patch_rows.append(
            {
                "fold": fold_id,
                "num_train": int(len(tr_idx)),
                "num_val": int(len(va_idx)),
                "patch_acc": patch_acc,
                "patch_macro_f1": patch_macro,
                "val_slides": ",".join(val_slides),
            }
        )
        fold_wsi_rows.append(
            {
                "fold": fold_id,
                "num_val_slides": int(len(val_slides)),
                "wsi_acc_vote": float(wsi_eval["acc_vote"]),
                "wsi_acc_prob_avg": float(wsi_eval["acc_prob_avg"]),
                "val_slides": ",".join(val_slides),
            }
        )

        fold_ckpt = {
            "state_dict": best_state,
            "feature_dim": int(train_x.shape[1]),
            "class_names": CLASS_NAMES,
            "hidden_dim": config.hidden_dim,
            "dropout": config.dropout,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "fold": fold_id,
            "config": asdict(config),
        }
        torch.save(fold_ckpt, out / "checkpoints" / f"fold_{fold_id}.pt")

        if patch_macro > best_fold_macro_f1:
            best_fold_macro_f1 = patch_macro
            best_fold_payload = fold_ckpt

        print(
            f"[Fold {fold_id}] patch_acc={patch_acc:.4f} patch_macro_f1={patch_macro:.4f} "
            f"wsi_vote={wsi_eval['acc_vote']:.4f} wsi_prob={wsi_eval['acc_prob_avg']:.4f}"
        )

    patch_df = pd.DataFrame(fold_patch_rows)
    wsi_df = pd.DataFrame(fold_wsi_rows)

    patch_df.to_csv(out / "fold_patch_metrics.csv", index=False)
    wsi_df.to_csv(out / "fold_wsi_metrics.csv", index=False)

    summary = {
        "cv_folds": cv_folds,
        "num_samples": int(len(frame)),
        "num_slides": int(len(unique_slides)),
        "label_dist": frame["label"].value_counts().to_dict(),
        "patch_macro_f1_mean": float(patch_df["patch_macro_f1"].mean()),
        "patch_macro_f1_std": float(patch_df["patch_macro_f1"].std(ddof=0)),
        "wsi_acc_vote_mean": float(wsi_df["wsi_acc_vote"].mean()),
        "wsi_acc_prob_avg_mean": float(wsi_df["wsi_acc_prob_avg"].mean()),
        "best_fold_patch_macro_f1": float(best_fold_macro_f1),
    }

    if best_fold_payload is None:
        raise RuntimeError("No best fold payload")

    torch.save(best_fold_payload, out / "best_patch_classifier.pt")
    (out / "cv_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved best model: {out / 'best_patch_classifier.pt'}")


if __name__ == "__main__":
    main()
