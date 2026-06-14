#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import openslide
import pandas as pd
from shapely.geometry import Point
from shapely.geometry import box as shapely_box

from wsi_common import RegionAnnotation, SEVERITY, parse_wsi_regions, patch_quality_metrics, pil_to_rgb_array


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract WSI patches with ROI-balanced sampling")
    parser.add_argument("--wsi-dir", required=True)
    parser.add_argument("--xml-dir", default="")
    parser.add_argument("--wsi-glob", default="A*.svs")
    parser.add_argument("--out-dir", required=True)

    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--sampling-level", type=int, default=-1)

    parser.add_argument("--white-thresh", type=float, default=220.0)
    parser.add_argument("--var-thresh", type=float, default=18.0)
    parser.add_argument("--min-tissue-ratio", type=float, default=0.05)

    parser.add_argument("--sampler-mode", choices=["roi_balanced", "global"], default="roi_balanced")
    parser.add_argument("--pos-per-class-per-slide", type=int, default=64)
    parser.add_argument("--neg-ratio", type=float, default=1.0)
    parser.add_argument("--pos-min-overlap", type=float, default=0.05)
    parser.add_argument("--neg-min-distance", type=float, default=256.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidate-scan-multiplier", type=float, default=20.0)

    parser.add_argument("--max-patches-per-slide", type=int, default=600)
    parser.add_argument("--assign-normal-if-no-overlap", action="store_true", default=False)
    parser.add_argument("--save-patches", action="store_true", default=True)
    parser.add_argument("--no-save-patches", dest="save_patches", action="store_false")
    return parser.parse_args()


def make_tissue_mask(slide: openslide.OpenSlide, sampling_level: int, white_thresh: float) -> np.ndarray:
    dim = slide.level_dimensions[sampling_level]
    rgb = np.asarray(slide.read_region((0, 0), sampling_level, dim).convert("RGB"), dtype=np.uint8)
    gray = rgb.mean(axis=2)
    mask = (gray < white_thresh).astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def iter_dynamic_candidates(slide, level, sampling_level, patch_size, stride, tissue_mask, min_tissue_ratio):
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
            coarse_ratio = float(window.mean())
            if coarse_ratio < min_tissue_ratio:
                continue
            x0 = int(round(x_s * down_sampling))
            y0 = int(round(y_s * down_sampling))
            if x0 + patch_size_l0 > w0 or y0 + patch_size_l0 > h0:
                continue
            key = (x0, y0)
            if key in seen:
                continue
            seen.add(key)
            yield x0, y0, coarse_ratio


def classify_overlap(patch_poly, regions: List[RegionAnnotation], pos_min_overlap: float):
    if not regions:
        return None, "", 0.0, float("inf")

    patch_area = float(patch_poly.area)
    center = Point((patch_poly.bounds[0] + patch_poly.bounds[2]) / 2.0, (patch_poly.bounds[1] + patch_poly.bounds[3]) / 2.0)
    hits = []
    min_dist = float("inf")

    for region in regions:
        inter = patch_poly.intersection(region.polygon)
        if not inter.is_empty:
            ratio = float(inter.area) / patch_area
            if ratio > 0:
                hits.append((region.label, region.region_id, ratio))
        d = float(center.distance(region.polygon))
        if d < min_dist:
            min_dist = d

    if not hits:
        return None, "", 0.0, min_dist

    qualified = [h for h in hits if h[2] >= pos_min_overlap]
    if not qualified:
        return None, "", max(h[2] for h in hits), min_dist

    max_sev = max(SEVERITY[h[0]] for h in qualified)
    sev_hits = [h for h in qualified if SEVERITY[h[0]] == max_sev]
    sev_hits.sort(key=lambda h: h[2], reverse=True)
    label, region_id, overlap = sev_hits[0]
    return label, region_id, overlap, min_dist


def save_patch_image(slide, out_dir, slide_id, x0, y0, level, patch_size):
    down_target = float(slide.level_downsamples[level])
    x_level = int(round(x0 / down_target))
    y_level = int(round(y0 / down_target))
    slide_dir = out_dir / "patches" / slide_id
    slide_dir.mkdir(parents=True, exist_ok=True)
    patch_path = slide_dir / f"{slide_id}_x{x_level}_y{y_level}.png"
    patch = slide.read_region((x0, y0), level, (patch_size, patch_size)).convert("RGB")
    patch.save(patch_path)
    return str(patch_path.relative_to(out_dir))


def select_roi_balanced(candidates, target_classes, pos_per_class_per_slide, neg_ratio, max_patches_per_slide, seed):
    rng = np.random.default_rng(seed)
    pos_by_class = defaultdict(list)
    neg_pool = []

    for row in candidates:
        if row["sample_type"] == "pos":
            pos_by_class[row["label"]].append(row)
        elif row["sample_type"] == "neg":
            neg_pool.append(row)

    selected_pos = []
    for cls in target_classes:
        pool = pos_by_class.get(cls, [])
        if not pool:
            continue
        idx = np.arange(len(pool))
        rng.shuffle(idx)
        take = min(pos_per_class_per_slide, len(pool))
        selected_pos.extend([pool[i] for i in idx[:take]])

    rng.shuffle(neg_pool)
    target_neg = int(round(len(selected_pos) * max(0.0, neg_ratio)))
    selected_neg = neg_pool[:target_neg]

    selected = selected_pos + selected_neg
    if max_patches_per_slide > 0 and len(selected) > max_patches_per_slide:
        pos_only = [r for r in selected if r["sample_type"] == "pos"]
        neg_only = [r for r in selected if r["sample_type"] == "neg"]
        if len(pos_only) >= max_patches_per_slide:
            selected = pos_only[:max_patches_per_slide]
        else:
            selected = pos_only + neg_only[: max_patches_per_slide - len(pos_only)]

    return selected


def select_global(candidates, max_patches_per_slide, seed):
    rng = np.random.default_rng(seed)
    if not candidates:
        return []
    idx = np.arange(len(candidates))
    rng.shuffle(idx)
    if max_patches_per_slide > 0:
        idx = idx[:max_patches_per_slide]
    return [candidates[i] for i in idx]


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wsi_paths = sorted(Path(args.wsi_dir).glob(args.wsi_glob))
    if not wsi_paths:
        raise FileNotFoundError(f"No WSI matched pattern {args.wsi_glob} in {args.wsi_dir}")

    xml_dir = Path(args.xml_dir) if args.xml_dir else None

    all_rows = []
    slide_summaries = []

    for slide_idx, wsi_path in enumerate(wsi_paths):
        slide_id = wsi_path.stem
        t0 = time.time()
        slide_seed = args.seed + slide_idx

        slide = openslide.OpenSlide(str(wsi_path))
        level = args.level
        sampling_level = args.sampling_level if args.sampling_level >= 0 else slide.level_count - 1

        xml_path = (xml_dir / f"{slide_id}.xml") if xml_dir else None
        regions = parse_wsi_regions(xml_path) if (xml_path and xml_path.exists()) else []
        target_classes = sorted({r.label for r in regions if r.label != "Normal"}, key=lambda x: SEVERITY[x], reverse=True)

        tissue_mask = make_tissue_mask(slide, sampling_level=sampling_level, white_thresh=args.white_thresh)
        down_target = float(slide.level_downsamples[level])
        patch_size_l0 = float(args.patch_size * down_target)

        target_pos_total = len(target_classes) * args.pos_per_class_per_slide
        target_neg_total = int(round(target_pos_total * max(0.0, args.neg_ratio)))
        scan_cap = int(max(100, args.max_patches_per_slide * max(1.0, args.candidate_scan_multiplier)))

        candidate_rows = []
        pos_counts = defaultdict(int)
        neg_count = 0
        visited = 0
        quality_passed = 0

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

            quality_passed += 1
            patch_poly = shapely_box(x0, y0, x0 + patch_size_l0, y0 + patch_size_l0)
            label, source_region, overlap_ratio, min_dist = classify_overlap(
                patch_poly=patch_poly,
                regions=regions,
                pos_min_overlap=args.pos_min_overlap,
            )

            final_label = None
            sample_type = ""
            label_source = ""
            if label is not None:
                final_label = label
                sample_type = "pos"
                label_source = "region"
                pos_counts[label] += 1
            else:
                if args.sampler_mode == "global" and args.assign_normal_if_no_overlap:
                    final_label = "Normal"
                    sample_type = "neg"
                    label_source = "global"
                    neg_count += 1
                elif min_dist >= args.neg_min_distance or not math.isfinite(min_dist):
                    final_label = "Normal"
                    sample_type = "neg"
                    label_source = "negative"
                    neg_count += 1

            if final_label is None:
                continue

            x_level = int(round(x0 / down_target))
            y_level = int(round(y0 / down_target))
            candidate_rows.append(
                {
                    "slide_id": slide_id,
                    "wsi_path": str(wsi_path),
                    "xml_path": str(xml_path) if xml_path else "",
                    "patch_path": "",
                    "x_level": x_level,
                    "y_level": y_level,
                    "x0": x0,
                    "y0": y0,
                    "level": level,
                    "patch_size": args.patch_size,
                    "label": final_label,
                    "sample_type": sample_type,
                    "label_source": label_source,
                    "source_region": source_region,
                    "overlap_ratio": float(overlap_ratio),
                    "distance_to_roi": float(min_dist if math.isfinite(min_dist) else -1.0),
                    "coarse_tissue_ratio": float(coarse_ratio),
                    "tissue_ratio": float(quality["tissue_ratio"]),
                    "pixel_mean": float(quality["pixel_mean"]),
                    "pixel_var": float(quality["pixel_var"]),
                    "filter_flags": "keep",
                }
            )

            if args.sampler_mode == "roi_balanced" and target_classes:
                ready_pos = all(pos_counts.get(c, 0) >= args.pos_per_class_per_slide for c in target_classes)
                if ready_pos and neg_count >= target_neg_total:
                    break
            if len(candidate_rows) >= scan_cap:
                break

        if args.sampler_mode == "roi_balanced":
            selected = select_roi_balanced(
                candidates=candidate_rows,
                target_classes=target_classes,
                pos_per_class_per_slide=args.pos_per_class_per_slide,
                neg_ratio=args.neg_ratio,
                max_patches_per_slide=args.max_patches_per_slide,
                seed=slide_seed,
            )
        else:
            selected = select_global(candidate_rows, args.max_patches_per_slide, slide_seed)

        if args.save_patches:
            for row in selected:
                row["patch_path"] = save_patch_image(
                    slide=slide,
                    out_dir=out_dir,
                    slide_id=slide_id,
                    x0=int(row["x0"]),
                    y0=int(row["y0"]),
                    level=level,
                    patch_size=args.patch_size,
                )

        slide.close()
        all_rows.extend(selected)

        label_dist = pd.Series([r["label"] for r in selected]).value_counts().to_dict() if selected else {}
        sample_dist = pd.Series([r["sample_type"] for r in selected]).value_counts().to_dict() if selected else {}

        slide_summaries.append(
            {
                "slide_id": slide_id,
                "num_regions": len(regions),
                "target_classes": target_classes,
                "visited_candidates": visited,
                "quality_passed_candidates": quality_passed,
                "scan_candidate_rows": len(candidate_rows),
                "selected_patches": len(selected),
                "selected_label_dist": label_dist,
                "selected_sample_type_dist": sample_dist,
                "seconds": round(time.time() - t0, 4),
            }
        )
        print(f"[{slide_id}] visited={visited} quality={quality_passed} scanned={len(candidate_rows)} selected={len(selected)} labels={label_dist}")

    manifest = pd.DataFrame(all_rows)
    manifest_path = out_dir / "patch_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    summary = {
        "num_slides": len(slide_summaries),
        "num_patches": int(len(all_rows)),
        "slides": slide_summaries,
        "config": vars(args),
    }
    summary_path = out_dir / "extract_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    overall_labels = manifest["label"].value_counts().to_dict() if not manifest.empty else {}
    overall_samples = manifest["sample_type"].value_counts().to_dict() if not manifest.empty else {}

    print(f"Saved manifest: {manifest_path}")
    print(f"Overall label dist: {overall_labels}")
    print(f"Overall sample_type dist: {overall_samples}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
