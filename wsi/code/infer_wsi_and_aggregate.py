#!/usr/bin/env python3
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np
import openslide
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from wsi_common import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    FeatureMLP,
    auto_find_uni_weights,
    build_transform,
    derive_wsi_gt_label,
    load_uni_model,
    parse_wsi_regions,
    patch_quality_metrics,
    pil_to_rgb_array,
    resolve_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run WSI inference + aggregation with speed/accuracy profiles")
    parser.add_argument("--wsi-dir", required=True)
    parser.add_argument("--xml-dir", default="")
    parser.add_argument("--wsi-glob", default="A*.svs")
    parser.add_argument("--classifier-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--weights-path", default="")
    parser.add_argument("--device", default="auto")

    parser.add_argument("--profile", choices=["accuracy", "speed"], default="accuracy")
    parser.add_argument("--candidate-budget", type=int, default=0)
    parser.add_argument("--infer-budget", type=int, default=0)
    parser.add_argument("--batch-size-grid", default="2,4,8,16")

    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--sampling-level", type=int, default=-1)
    parser.add_argument("--white-thresh", type=float, default=220.0)
    parser.add_argument("--var-thresh", type=float, default=18.0)
    parser.add_argument("--min-tissue-ratio", type=float, default=0.05)
    return parser.parse_args()


def parse_batch_grid(spec: str) -> List[int]:
    vals = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        vals.append(int(item))
    vals = sorted(set(v for v in vals if v > 0))
    if not vals:
        vals = [2, 4, 8, 16]
    return vals


def profile_defaults(profile: str) -> Tuple[int, int]:
    if profile == "accuracy":
        return 2048, 128
    return 512, 32


def make_tissue_mask(slide: openslide.OpenSlide, sampling_level: int, white_thresh: float) -> np.ndarray:
    dim = slide.level_dimensions[sampling_level]
    rgb = np.asarray(slide.read_region((0, 0), sampling_level, dim).convert("RGB"), dtype=np.uint8)
    gray = rgb.mean(axis=2)
    mask = (gray < white_thresh).astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def iter_dynamic_candidates(
    slide: openslide.OpenSlide,
    level: int,
    sampling_level: int,
    patch_size: int,
    stride: int,
    tissue_mask: np.ndarray,
    min_tissue_ratio: float,
) -> Iterable[Tuple[int, int, float]]:
    down_target = float(slide.level_downsamples[level])
    down_sampling = float(slide.level_downsamples[sampling_level])

    patch_sampling = max(1, int(round(patch_size * down_target / down_sampling)))
    stride_sampling = max(1, int(round(stride * down_target / down_sampling)))

    h_mask, w_mask = tissue_mask.shape
    w0, h0 = slide.level_dimensions[0]
    patch_size_l0 = int(round(patch_size * down_target))

    seen = set()
    for y_s in range(0, max(1, h_mask - patch_sampling + 1), stride_sampling):
        for x_s in range(0, max(1, w_mask - patch_sampling + 1), stride_sampling):
            window = tissue_mask[y_s : y_s + patch_sampling, x_s : x_s + patch_sampling]
            if window.size == 0:
                continue
            ratio = float(window.mean())
            if ratio < min_tissue_ratio:
                continue
            x0 = int(round(x_s * down_sampling))
            y0 = int(round(y_s * down_sampling))
            if x0 + patch_size_l0 > w0 or y0 + patch_size_l0 > h0:
                continue
            key = (x0, y0)
            if key in seen:
                continue
            seen.add(key)
            yield x0, y0, ratio


def collect_candidates(slide: openslide.OpenSlide, args: argparse.Namespace, candidate_budget: int) -> Tuple[List[Dict[str, float]], int]:
    level = args.level
    sampling_level = args.sampling_level if args.sampling_level >= 0 else slide.level_count - 1
    tissue_mask = make_tissue_mask(slide, sampling_level, white_thresh=args.white_thresh)
    down_target = float(slide.level_downsamples[level])

    candidates: List[Dict[str, float]] = []
    visited = 0

    for x0, y0, coarse_ratio in iter_dynamic_candidates(
        slide=slide,
        level=level,
        sampling_level=sampling_level,
        patch_size=args.patch_size,
        stride=args.stride,
        tissue_mask=tissue_mask,
        min_tissue_ratio=args.min_tissue_ratio,
    ):
        visited += 1
        patch = slide.read_region((x0, y0), level, (args.patch_size, args.patch_size)).convert("RGB")
        rgb = pil_to_rgb_array(patch)
        quality = patch_quality_metrics(rgb, white_thresh=args.white_thresh)
        if quality["tissue_ratio"] < args.min_tissue_ratio:
            continue
        if quality["pixel_mean"] >= args.white_thresh:
            continue
        if quality["pixel_var"] < args.var_thresh:
            continue

        score = float(quality["tissue_ratio"] * (quality["pixel_var"] + 1.0))
        candidates.append(
            {
                "x0": float(x0),
                "y0": float(y0),
                "x_level": float(int(round(x0 / down_target))),
                "y_level": float(int(round(y0 / down_target))),
                "coarse_tissue_ratio": float(coarse_ratio),
                "tissue_ratio": float(quality["tissue_ratio"]),
                "pixel_mean": float(quality["pixel_mean"]),
                "pixel_var": float(quality["pixel_var"]),
                "score": score,
            }
        )
        if candidate_budget > 0 and len(candidates) >= candidate_budget:
            break

    return candidates, visited


def select_for_inference(candidates: List[Dict[str, float]], infer_budget: int) -> List[Dict[str, float]]:
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda row: float(row["score"]), reverse=True)
    if infer_budget > 0:
        ordered = ordered[:infer_budget]
    return ordered


def aggregate_vote(prob_mat: np.ndarray, pred_indices: np.ndarray) -> str:
    if len(pred_indices) == 0:
        return "Normal"
    counts = Counter(pred_indices.tolist())
    max_cnt = max(counts.values())
    tied = [idx for idx, cnt in counts.items() if cnt == max_cnt]
    if len(tied) == 1:
        return CLASS_NAMES[tied[0]]
    mean_probs = prob_mat.mean(axis=0)
    best_idx = max(tied, key=lambda idx: float(mean_probs[idx]))
    return CLASS_NAMES[best_idx]


def infer_one_batch(model_uni, model_head, scaler_mean, scaler_scale, batch_tensors: torch.Tensor, device: torch.device) -> np.ndarray:
    emb = model_uni(batch_tensors)
    normalized = (emb - scaler_mean) / scaler_scale
    logits = model_head(normalized)
    probs = torch.softmax(logits, dim=1)
    return probs.detach().cpu().numpy()


def auto_choose_batch_size(
    batch_grid: List[int],
    sample_tensors: List[torch.Tensor],
    model_uni,
    model_head,
    scaler_mean,
    scaler_scale,
    device: torch.device,
) -> int:
    if not sample_tensors:
        return batch_grid[0]

    best_bs = batch_grid[0]
    best_tput = -1.0

    with torch.inference_mode():
        for bs in batch_grid:
            tensors = []
            while len(tensors) < bs:
                tensors.extend(sample_tensors)
            tensors = tensors[:bs]
            batch = torch.stack(tensors, dim=0).to(device, non_blocking=True)

            _ = infer_one_batch(model_uni, model_head, scaler_mean, scaler_scale, batch, device)
            t0 = time.time()
            _ = infer_one_batch(model_uni, model_head, scaler_mean, scaler_scale, batch, device)
            dt = time.time() - t0
            if dt <= 0:
                continue
            tput = bs / dt
            if tput > best_tput:
                best_tput = tput
                best_bs = bs

    return best_bs


def update_pareto_summary(out_dir: Path) -> None:
    entries = {}
    for profile in ["accuracy", "speed"]:
        m_path = out_dir / f"wsi_metrics_{profile}.json"
        l_path = out_dir / f"wsi_latency_{profile}.csv"
        if m_path.exists() and l_path.exists():
            metrics = json.loads(m_path.read_text(encoding="utf-8"))
            lat = pd.read_csv(l_path)
            entries[profile] = {
                "acc_prob_avg": metrics.get("acc_prob_avg"),
                "acc_vote": metrics.get("acc_vote"),
                "mean_total_sec": float(lat["total_sec"].mean()) if not lat.empty else None,
                "p95_total_sec": float(lat["total_sec"].quantile(0.95)) if not lat.empty else None,
                "mean_throughput_patch_per_sec": float(lat["throughput_patch_per_sec"].mean()) if not lat.empty else None,
            }

    summary = {"profiles": entries}
    if "accuracy" in entries and "speed" in entries:
        a = entries["accuracy"].get("mean_total_sec")
        s = entries["speed"].get("mean_total_sec")
        if a and s and s > 0:
            summary["speedup_over_accuracy_profile"] = a / s

    (out_dir / "pareto_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
    torch.set_num_threads(8)
    try:
        torch.set_num_interop_threads(2)
    except Exception:
        pass

    candidate_default, infer_default = profile_defaults(args.profile)
    candidate_budget = args.candidate_budget if args.candidate_budget > 0 else candidate_default
    infer_budget = args.infer_budget if args.infer_budget > 0 else infer_default
    batch_grid = parse_batch_grid(args.batch_size_grid)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wsi_paths = sorted(Path(args.wsi_dir).glob(args.wsi_glob))
    if not wsi_paths:
        raise FileNotFoundError(f"No WSI matched {args.wsi_glob} in {args.wsi_dir}")

    device = resolve_device(args.device)
    weights_path = Path(args.weights_path) if args.weights_path else auto_find_uni_weights()

    checkpoint = torch.load(args.classifier_path, map_location="cpu")
    feature_dim = int(checkpoint.get("feature_dim", 1024))
    hidden_dim = int(checkpoint.get("hidden_dim", checkpoint.get("config", {}).get("hidden_dim", 256)))
    dropout = float(checkpoint.get("dropout", checkpoint.get("config", {}).get("dropout", 0.3)))

    model_uni = load_uni_model(weights_path=weights_path, device=device)
    model_head = FeatureMLP(feature_dim, hidden_dim, len(CLASS_NAMES), dropout)
    model_head.load_state_dict(checkpoint["state_dict"])
    model_head.to(device).eval()

    scaler_mean = torch.tensor(checkpoint['scaler_mean'], dtype=torch.float32, device=device)
    scaler_scale = torch.tensor(checkpoint['scaler_scale'], dtype=torch.float32, device=device)
    transform = build_transform()

    chosen_batch_size = None
    patch_rows: List[Dict[str, object]] = []
    wsi_rows: List[Dict[str, object]] = []
    latency_rows: List[Dict[str, object]] = []

    xml_dir = Path(args.xml_dir) if args.xml_dir else None

    for wsi_idx, wsi_path in enumerate(wsi_paths):
        slide_id = wsi_path.stem
        t_slide_start = time.time()

        slide = openslide.OpenSlide(str(wsi_path))

        regions = []
        gt_label = ""
        if xml_dir:
            xml_path = xml_dir / f"{slide_id}.xml"
            if xml_path.exists():
                regions = parse_wsi_regions(xml_path)
                gt_label = derive_wsi_gt_label(regions)

        t_extract = time.time()
        candidates, visited = collect_candidates(slide=slide, args=args, candidate_budget=candidate_budget)
        selected = select_for_inference(candidates, infer_budget=infer_budget)
        extract_sec = time.time() - t_extract

        batch_autotune_sec = 0.0
        if chosen_batch_size is None:
            samples = []
            for item in selected[: max(batch_grid)]:
                patch = slide.read_region((int(item["x0"]), int(item["y0"])), args.level, (args.patch_size, args.patch_size)).convert("RGB")
                samples.append(transform(patch))
            t_autotune = time.time()
            chosen_batch_size = auto_choose_batch_size(
                batch_grid=batch_grid,
                sample_tensors=samples,
                model_uni=model_uni,
                model_head=model_head,
                scaler_mean=scaler_mean,
                scaler_scale=scaler_scale,
                device=device,
            )
            batch_autotune_sec = time.time() - t_autotune

        t_infer = time.time()
        all_probs: List[np.ndarray] = []
        all_pred_indices: List[int] = []

        with torch.inference_mode():
            for start in range(0, len(selected), chosen_batch_size):
                chunk = selected[start : start + chosen_batch_size]
                if not chunk:
                    continue
                tensors = []
                for item in chunk:
                    patch = slide.read_region((int(item["x0"]), int(item["y0"])), args.level, (args.patch_size, args.patch_size)).convert("RGB")
                    tensors.append(transform(patch))

                batch = torch.stack(tensors, dim=0).to(device, non_blocking=True)
                t_batch = time.time()
                probs = infer_one_batch(model_uni, model_head, scaler_mean, scaler_scale, batch, device)
                batch_sec = time.time() - t_batch
                per_patch_ms = (batch_sec / max(1, len(chunk))) * 1000.0

                for i, item in enumerate(chunk):
                    pred_idx = int(np.argmax(probs[i]))
                    all_probs.append(probs[i])
                    all_pred_indices.append(pred_idx)
                    row = {
                        "profile": args.profile,
                        "slide_id": slide_id,
                        "x_level": int(item["x_level"]),
                        "y_level": int(item["y_level"]),
                        "x0": int(item["x0"]),
                        "y0": int(item["y0"]),
                        "predicted_label": CLASS_NAMES[pred_idx],
                        "model_latency_ms_per_patch": per_patch_ms,
                        "coarse_tissue_ratio": float(item["coarse_tissue_ratio"]),
                        "tissue_ratio": float(item["tissue_ratio"]),
                        "pixel_mean": float(item["pixel_mean"]),
                        "pixel_var": float(item["pixel_var"]),
                        "score": float(item["score"]),
                    }
                    for cidx, cname in enumerate(CLASS_NAMES):
                        row[f"prob_{cname}"] = float(probs[i, cidx])
                    patch_rows.append(row)

        infer_sec = time.time() - t_infer
        total_sec_raw = time.time() - t_slide_start
        total_sec = max(0.0, total_sec_raw - batch_autotune_sec)
        slide.close()

        if all_probs:
            prob_mat = np.stack(all_probs, axis=0)
            pred_arr = np.array(all_pred_indices, dtype=np.int64)
            pred_vote = aggregate_vote(prob_mat, pred_arr)
            pred_prob_avg = CLASS_NAMES[int(np.argmax(prob_mat.mean(axis=0)))]
            conf_prob_avg = float(np.max(prob_mat.mean(axis=0)))
        else:
            pred_vote = "Normal"
            pred_prob_avg = "Normal"
            conf_prob_avg = 1.0

        wsi_rows.append(
            {
                "profile": args.profile,
                "slide_id": slide_id,
                "wsi_path": str(wsi_path),
                "gt_label": gt_label,
                "pred_vote": pred_vote,
                "pred_prob_avg": pred_prob_avg,
                "confidence_prob_avg": conf_prob_avg,
                "num_regions": len(regions),
                "visited_candidates": visited,
                "num_candidates": len(candidates),
                "num_patches": len(all_probs),
                "extract_sec": extract_sec,
                "infer_sec": infer_sec,
                "total_sec": total_sec,
                "throughput_patch_per_sec": (len(all_probs) / infer_sec) if infer_sec > 0 else 0.0,
                "batch_size_used": chosen_batch_size,
            }
        )

        latency_rows.append(
            {
                "slide_id": slide_id,
                "num_candidates": len(candidates),
                "num_patches": len(all_probs),
                "extract_sec": extract_sec,
                "infer_sec": infer_sec,
                "total_sec": total_sec,
                "throughput_patch_per_sec": (len(all_probs) / infer_sec) if infer_sec > 0 else 0.0,
                "batch_size_used": chosen_batch_size,
            }
        )

        print(
            f"[{args.profile}] [{slide_id}] candidates={len(candidates)} patches={len(all_probs)} "
            f"vote={pred_vote} prob={pred_prob_avg} gt={gt_label or 'NA'} total={total_sec:.2f}s"
        )

    wsi_df = pd.DataFrame(wsi_rows)
    patch_df = pd.DataFrame(patch_rows)
    lat_df = pd.DataFrame(latency_rows)

    wsi_pred_path = out_dir / f"wsi_predictions_{args.profile}.csv"
    patch_pred_path = out_dir / f"patch_predictions_{args.profile}.csv"
    lat_path = out_dir / f"wsi_latency_{args.profile}.csv"
    metrics_path = out_dir / f"wsi_metrics_{args.profile}.json"

    wsi_df.to_csv(wsi_pred_path, index=False)
    patch_df.to_csv(patch_pred_path, index=False)
    lat_df.to_csv(lat_path, index=False)

    eval_df = wsi_df[wsi_df["gt_label"].isin(CLASS_NAMES)].copy()
    metrics: Dict[str, object] = {
        "profile": args.profile,
        "candidate_budget": candidate_budget,
        "infer_budget": infer_budget,
        "batch_size_grid": batch_grid,
        "batch_size_used": chosen_batch_size,
        "num_wsi_total": int(len(wsi_df)),
        "num_wsi_with_gt": int(len(eval_df)),
        "config": vars(args),
    }

    if not eval_df.empty:
        y_true = [CLASS_TO_INDEX[x] for x in eval_df["gt_label"]]
        y_vote = [CLASS_TO_INDEX[x] for x in eval_df["pred_vote"]]
        y_prob = [CLASS_TO_INDEX[x] for x in eval_df["pred_prob_avg"]]

        metrics["acc_vote"] = float(accuracy_score(y_true, y_vote))
        metrics["acc_prob_avg"] = float(accuracy_score(y_true, y_prob))
        metrics["confusion_vote"] = confusion_matrix(y_true, y_vote, labels=list(range(len(CLASS_NAMES)))).tolist()
        metrics["confusion_prob_avg"] = confusion_matrix(y_true, y_prob, labels=list(range(len(CLASS_NAMES)))).tolist()
        metrics["report_vote"] = classification_report(
            y_true,
            y_vote,
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        )
        metrics["report_prob_avg"] = classification_report(
            y_true,
            y_prob,
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        )
    else:
        metrics["acc_vote"] = None
        metrics["acc_prob_avg"] = None

    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    update_pareto_summary(out_dir)

    print(json.dumps({"profile": args.profile, "acc_vote": metrics["acc_vote"], "acc_prob_avg": metrics["acc_prob_avg"]}, indent=2))
    print(f"Saved: {metrics_path}")


if __name__ == "__main__":
    main()
