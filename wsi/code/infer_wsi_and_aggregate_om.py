from __future__ import annotations

import argparse
import ctypes
import json
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path
from typing import Dict, List, Sequence

import acl
import numpy as np
import openslide
import pandas as pd
from PIL import Image

sys.path.insert(0, "/home/ma-user/work/wsi_phase2")
from wsi_common import CLASS_NAMES, derive_wsi_gt_label, parse_wsi_regions, patch_quality_metrics, pil_to_rgb_array


LESION_CLASSES = ["Benign", "InSitu", "Invasive"]
ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2


def binary_erode3(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask.astype(np.uint8, copy=False), 1, mode="constant", constant_values=0)
    neighbors = [padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]] for dy in range(3) for dx in range(3)]
    return np.minimum.reduce(neighbors).astype(np.uint8, copy=False)


def binary_dilate3(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask.astype(np.uint8, copy=False), 1, mode="constant", constant_values=0)
    neighbors = [padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]] for dy in range(3) for dx in range(3)]
    return np.maximum.reduce(neighbors).astype(np.uint8, copy=False)


def binary_open_close3(mask: np.ndarray) -> np.ndarray:
    opened = binary_dilate3(binary_erode3(mask))
    return binary_erode3(binary_dilate3(opened))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run WSI inference with OM model + ACL")
    parser.add_argument("--wsi-dir", required=True)
    parser.add_argument("--xml-dir", default="")
    parser.add_argument("--wsi-glob", default="A*.svs")
    parser.add_argument(
        "--om-path",
        default=str(Path(__file__).resolve().parents[1] / "models" / "bach_wsi_patch_classifier.om"),
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device-id", type=int, default=0)

    parser.add_argument("--profile", choices=["accuracy", "speed"], default="speed")
    parser.add_argument("--candidate-budget", type=int, default=256)
    parser.add_argument("--infer-budget", type=int, default=16)
    parser.add_argument("--adaptive-infer", action="store_true", default=False)
    parser.add_argument("--min-infer-budget", type=int, default=8)
    parser.add_argument("--adaptive-score-ratio", type=float, default=0.72)
    parser.add_argument("--slide-workers", type=int, default=0)
    parser.add_argument("--slide-prefetch-depth", type=int, default=0)
    parser.add_argument("--batch-size-grid", default="1,4")

    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--sampling-level", type=int, default=-1)
    parser.add_argument("--white-thresh", type=float, default=220.0)
    parser.add_argument("--var-thresh", type=float, default=18.0)
    parser.add_argument("--min-tissue-ratio", type=float, default=0.05)
    parser.add_argument("--coarse-var-factor", type=float, default=0.5)
    parser.add_argument("--refine-multiplier", type=int, default=2)
    parser.add_argument("--refine-cap", type=int, default=32)
    parser.add_argument("--refine-workers", type=int, default=6)
    parser.add_argument("--refine-group-span", type=int, default=1024)
    parser.add_argument("--refine-group-max-area-ratio", type=float, default=2.5)
    parser.add_argument("--prefetch-depth", type=int, default=2)
    parser.add_argument("--prefetch-workers", type=int, default=0)

    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--confidence-threshold", type=float, default=0.90)
    parser.add_argument("--lesion-threshold", type=float, default=0.85)
    parser.add_argument("--min-evidence-patches", type=int, default=8)
    return parser.parse_args()


def parse_batch_grid(spec: str) -> List[int]:
    vals = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        vals.append(int(item))
    vals = sorted(set(v for v in vals if v > 0))
    return vals if vals else [1, 4]


def profile_defaults(profile: str) -> tuple[int, int]:
    if profile == "accuracy":
        return 2048, 128
    return 512, 32


def make_sampling_rgb_and_mask(slide: openslide.OpenSlide, sampling_level: int, white_thresh: float) -> tuple[np.ndarray, np.ndarray]:
    dim = slide.level_dimensions[sampling_level]
    rgb = np.asarray(slide.read_region((0, 0), sampling_level, dim).convert("RGB"), dtype=np.uint8)
    gray = rgb.mean(axis=2)
    mask = (gray < white_thresh).astype(np.uint8)
    mask = binary_open_close3(mask)
    return rgb, mask


def integral_image(arr: np.ndarray) -> np.ndarray:
    arr64 = np.asarray(arr, dtype=np.float64)
    integ = np.cumsum(np.cumsum(arr64, axis=0), axis=1)
    return np.pad(integ, ((1, 0), (1, 0)), mode="constant")


def window_sums(integral: np.ndarray, ys: np.ndarray, xs: np.ndarray, size: int) -> np.ndarray:
    y2 = ys + size
    x2 = xs + size
    return integral[y2, x2] - integral[ys, x2] - integral[y2, xs] + integral[ys, xs]


def collect_coarse_candidates(
    slide: openslide.OpenSlide,
    sampling_rgb: np.ndarray,
    tissue_mask: np.ndarray,
    args: argparse.Namespace,
    refine_target: int,
) -> tuple[List[Dict[str, float]], int, int]:
    level = args.level
    sampling_level = args.sampling_level if args.sampling_level >= 0 else slide.level_count - 1
    down_target = float(slide.level_downsamples[level])
    down_sampling = float(slide.level_downsamples[sampling_level])

    patch_sampling = max(1, int(round(args.patch_size * down_target / down_sampling)))
    stride_sampling = max(1, int(round(args.stride * down_target / down_sampling)))
    patch_size_l0 = int(round(args.patch_size * down_target))
    h_mask, w_mask = tissue_mask.shape
    w0, h0 = slide.level_dimensions[0]

    y_positions = np.arange(0, max(1, h_mask - patch_sampling + 1), stride_sampling, dtype=np.int32)
    x_positions = np.arange(0, max(1, w_mask - patch_sampling + 1), stride_sampling, dtype=np.int32)
    if y_positions.size == 0 or x_positions.size == 0:
        return [], 0, 0

    ys_grid, xs_grid = np.meshgrid(y_positions, x_positions, indexing="ij")
    ys_flat = ys_grid.reshape(-1)
    xs_flat = xs_grid.reshape(-1)
    visited = int(xs_flat.size)
    area = float(patch_sampling * patch_sampling)

    gray = sampling_rgb.mean(axis=2, dtype=np.float32)
    gray_sq = gray * gray
    tissue_integral = integral_image(tissue_mask.astype(np.float32, copy=False))
    gray_integral = integral_image(gray)
    gray_sq_integral = integral_image(gray_sq)

    tissue_ratio = window_sums(tissue_integral, ys_flat, xs_flat, patch_sampling) / area
    coarse_mean = window_sums(gray_integral, ys_flat, xs_flat, patch_sampling) / area
    coarse_sq_mean = window_sums(gray_sq_integral, ys_flat, xs_flat, patch_sampling) / area
    coarse_var = np.maximum(coarse_sq_mean - np.square(coarse_mean), 0.0)

    x0 = np.rint(xs_flat.astype(np.float64) * down_sampling).astype(np.int32)
    y0 = np.rint(ys_flat.astype(np.float64) * down_sampling).astype(np.int32)

    valid = tissue_ratio >= args.min_tissue_ratio
    valid &= coarse_mean < args.white_thresh
    valid &= coarse_var >= (args.var_thresh * args.coarse_var_factor)
    valid &= (x0 + patch_size_l0) <= w0
    valid &= (y0 + patch_size_l0) <= h0
    if not np.any(valid):
        return [], visited, 0

    x0 = x0[valid]
    y0 = y0[valid]
    tissue_ratio = tissue_ratio[valid]
    coarse_mean = coarse_mean[valid]
    coarse_var = coarse_var[valid]

    coarse_score = tissue_ratio * (coarse_var + 1.0)
    coarse_total = int(coarse_score.size)
    if coarse_total == 0:
        return [], visited, 0

    if coarse_total > refine_target:
        keep = np.argpartition(coarse_score, -refine_target)[-refine_target:]
        order = keep[np.argsort(coarse_score[keep])[::-1]]
    else:
        order = np.argsort(coarse_score)[::-1]

    selected: List[Dict[str, float]] = []
    seen = set()
    for idx in order.tolist():
        key = (int(x0[idx]), int(y0[idx]))
        if key in seen:
            continue
        seen.add(key)
        selected.append(
            {
                "x0": float(x0[idx]),
                "y0": float(y0[idx]),
                "x_level": float(int(round(x0[idx] / down_target))),
                "y_level": float(int(round(y0[idx] / down_target))),
                "coarse_tissue_ratio": float(tissue_ratio[idx]),
                "coarse_pixel_mean": float(coarse_mean[idx]),
                "coarse_pixel_var": float(coarse_var[idx]),
                "coarse_score": float(coarse_score[idx]),
            }
        )
    return selected, visited, coarse_total


def refine_candidate_chunk(
    wsi_path: Path,
    coarse_chunk: Sequence[tuple[int, Dict[str, float]]],
    args: argparse.Namespace,
) -> List[tuple[int, Dict[str, float]]]:
    def split_refine_groups() -> List[List[tuple[int, Dict[str, float]]]]:
        if args.refine_group_span <= 0 or len(coarse_chunk) <= 1:
            return [[item] for item in coarse_chunk]

        ordered = sorted(
            coarse_chunk,
            key=lambda item: (
                int(item[1]["y_level"]) // max(1, args.patch_size),
                int(item[1]["x_level"]),
            ),
        )
        groups: List[List[tuple[int, Dict[str, float]]]] = []
        current: List[tuple[int, Dict[str, float]]] = []
        min_x = min_y = max_x = max_y = None

        def bbox_ok(new_min_x: int, new_min_y: int, new_max_x: int, new_max_y: int, patch_count: int) -> bool:
            width = (new_max_x - new_min_x) + args.patch_size
            height = (new_max_y - new_min_y) + args.patch_size
            if width > args.refine_group_span or height > args.refine_group_span:
                return False
            area_ratio = (width * height) / float(args.patch_size * args.patch_size * max(1, patch_count))
            return area_ratio <= args.refine_group_max_area_ratio

        for item in ordered:
            x_level = int(item[1]["x_level"])
            y_level = int(item[1]["y_level"])
            if not current:
                current = [item]
                min_x = max_x = x_level
                min_y = max_y = y_level
                continue

            cand_min_x = min(min_x, x_level)
            cand_min_y = min(min_y, y_level)
            cand_max_x = max(max_x, x_level)
            cand_max_y = max(max_y, y_level)
            if bbox_ok(cand_min_x, cand_min_y, cand_max_x, cand_max_y, len(current) + 1):
                current.append(item)
                min_x, min_y, max_x, max_y = cand_min_x, cand_min_y, cand_max_x, cand_max_y
            else:
                groups.append(current)
                current = [item]
                min_x = max_x = x_level
                min_y = max_y = y_level

        if current:
            groups.append(current)
        return groups

    slide = openslide.OpenSlide(str(wsi_path))
    try:
        refined: List[tuple[int, Dict[str, float]]] = []
        down_target = float(slide.level_downsamples[args.level])
        for group in split_refine_groups():
            min_x_level = min(int(item[1]["x_level"]) for item in group)
            min_y_level = min(int(item[1]["y_level"]) for item in group)
            max_x_level = max(int(item[1]["x_level"]) for item in group)
            max_y_level = max(int(item[1]["y_level"]) for item in group)
            region_w = (max_x_level - min_x_level) + args.patch_size
            region_h = (max_y_level - min_y_level) + args.patch_size
            region_x0 = int(round(min_x_level * down_target))
            region_y0 = int(round(min_y_level * down_target))
            region_rgb = pil_to_rgb_array(
                slide.read_region((region_x0, region_y0), args.level, (region_w, region_h)).convert("RGB")
            )

            for index, item in group:
                x0 = int(item["x0"])
                y0 = int(item["y0"])
                x_level = int(item["x_level"])
                y_level = int(item["y_level"])
                dx = x_level - min_x_level
                dy = y_level - min_y_level
                rgb = region_rgb[dy : dy + args.patch_size, dx : dx + args.patch_size]
                if rgb.shape[0] != args.patch_size or rgb.shape[1] != args.patch_size:
                    continue
                rgb = np.ascontiguousarray(rgb)
                quality = patch_quality_metrics(rgb, white_thresh=args.white_thresh)
                if quality["tissue_ratio"] < args.min_tissue_ratio:
                    continue
                if quality["pixel_mean"] >= args.white_thresh:
                    continue
                if quality["pixel_var"] < args.var_thresh:
                    continue
                score = float(quality["tissue_ratio"] * (quality["pixel_var"] + 1.0))
                refined.append(
                    (
                        index,
                        {
                            "x0": float(x0),
                            "y0": float(y0),
                            "x_level": float(x_level),
                            "y_level": float(y_level),
                            "coarse_tissue_ratio": float(item["coarse_tissue_ratio"]),
                            "coarse_pixel_mean": float(item["coarse_pixel_mean"]),
                            "coarse_pixel_var": float(item["coarse_pixel_var"]),
                            "coarse_score": float(item["coarse_score"]),
                            "tissue_ratio": float(quality["tissue_ratio"]),
                            "pixel_mean": float(quality["pixel_mean"]),
                            "pixel_var": float(quality["pixel_var"]),
                            "score": score,
                            "cached_rgb": rgb,
                        },
                    )
                )
        return refined
    finally:
        slide.close()


def collect_candidates(
    slide: openslide.OpenSlide,
    wsi_path: Path,
    args: argparse.Namespace,
    candidate_budget: int,
):
    level = args.level
    sampling_level = args.sampling_level if args.sampling_level >= 0 else slide.level_count - 1
    sampling_rgb, tissue_mask = make_sampling_rgb_and_mask(slide, sampling_level, white_thresh=args.white_thresh)
    down_target = float(slide.level_downsamples[level])
    refine_target = max(args.refine_cap, infer_budget_floor(candidate_budget, args))
    candidates: List[Dict[str, float]] = []
    coarse_candidates, visited, coarse_total = collect_coarse_candidates(
        slide=slide,
        sampling_rgb=sampling_rgb,
        tissue_mask=tissue_mask,
        args=args,
        refine_target=refine_target,
    )
    refine_limit = len(coarse_candidates)
    refined_reads = refine_limit
    indexed_candidates = list(enumerate(coarse_candidates[:refine_limit]))

    # On the current notebook, 6 workers is the best tested refinement-parallel point for 32 refined reads.
    refine_workers = args.refine_workers if args.refine_workers > 0 else min(6, max(1, refine_limit // 5))
    if refine_workers <= 1 or refine_limit <= 1:
        refined_pairs = refine_candidate_chunk(wsi_path=wsi_path, coarse_chunk=indexed_candidates, args=args)
    else:
        chunk_size = max(1, (len(indexed_candidates) + refine_workers - 1) // refine_workers)
        chunks = [indexed_candidates[i : i + chunk_size] for i in range(0, len(indexed_candidates), chunk_size)]
        refined_pairs: List[tuple[int, Dict[str, float]]] = []
        with ThreadPoolExecutor(max_workers=refine_workers) as executor:
            for result in executor.map(lambda chunk: refine_candidate_chunk(wsi_path=wsi_path, coarse_chunk=chunk, args=args), chunks):
                refined_pairs.extend(result)

    refined_pairs.sort(key=lambda item: item[0])
    for _, candidate in refined_pairs:
        candidates.append(candidate)
        if candidate_budget > 0 and len(candidates) >= candidate_budget:
            break
    return candidates, visited, coarse_total, refined_reads


def infer_budget_floor(candidate_budget: int, args: argparse.Namespace) -> int:
    infer_budget = args.infer_budget if args.infer_budget > 0 else profile_defaults(args.profile)[1]
    return max(infer_budget * max(1, args.refine_multiplier), infer_budget)


def select_for_inference(candidates: List[Dict[str, float]], infer_budget: int) -> List[Dict[str, float]]:
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda row: float(row["score"]), reverse=True)
    if infer_budget <= 0:
        return ordered
    return ordered[:infer_budget]


def select_for_inference_adaptive(
    candidates: List[Dict[str, float]],
    infer_budget: int,
    args: argparse.Namespace,
) -> List[Dict[str, float]]:
    ordered = select_for_inference(candidates, infer_budget)
    if not args.adaptive_infer or not ordered:
        return ordered

    if infer_budget <= 0 or len(ordered) <= args.min_infer_budget:
        return ordered

    min_budget = max(1, min(args.min_infer_budget, len(ordered)))
    top_score = float(ordered[0]["score"])
    threshold = top_score * args.adaptive_score_ratio

    cut = len(ordered)
    for idx in range(min_budget, len(ordered)):
        if float(ordered[idx]["score"]) < threshold:
            cut = idx
            break
    return ordered[:cut]


def preprocess_rgb_array(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(Image.fromarray(rgb).resize((224, 224)), dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    return ((arr - mean) / std).astype(np.float32)


def preprocess_patch(image: Image.Image) -> np.ndarray:
    return preprocess_rgb_array(np.asarray(image.convert("RGB"), dtype=np.uint8))


def preprocess_selected_chunk(
    wsi_path: Path,
    chunk: Sequence[Dict[str, float]],
    args: argparse.Namespace,
) -> np.ndarray:
    if all("cached_rgb" in item for item in chunk):
        arrays = [preprocess_rgb_array(item["cached_rgb"]) for item in chunk]
        return np.stack(arrays, axis=0).astype(np.float32)

    slide = openslide.OpenSlide(str(wsi_path))
    try:
        arrays = []
        for item in chunk:
            if "cached_rgb" in item:
                arrays.append(preprocess_rgb_array(item["cached_rgb"]))
            else:
                patch = slide.read_region((int(item["x0"]), int(item["y0"])), args.level, (args.patch_size, args.patch_size)).convert("RGB")
                arrays.append(preprocess_patch(patch))
        return np.stack(arrays, axis=0).astype(np.float32)
    finally:
        slide.close()


def iter_preprocessed_chunks(
    wsi_path: Path,
    selected: Sequence[Dict[str, float]],
    args: argparse.Namespace,
    chunk_size: int,
    prefetch_depth: int,
):
    if not selected:
        return

    chunks = [selected[start : start + chunk_size] for start in range(0, len(selected), chunk_size)]
    prefetch_workers = args.prefetch_workers if args.prefetch_workers > 0 else min(4, max(1, len(chunks) // 4))

    if prefetch_depth <= 0:
        for chunk in chunks:
            yield chunk, preprocess_selected_chunk(wsi_path=wsi_path, chunk=chunk, args=args)
        return

    q: queue.Queue = queue.Queue(maxsize=max(1, prefetch_depth))
    sentinel = object()

    def producer() -> None:
        try:
            if prefetch_workers <= 1 or len(chunks) <= 1:
                for chunk in chunks:
                    q.put((chunk, preprocess_selected_chunk(wsi_path=wsi_path, chunk=chunk, args=args)))
            else:
                with ThreadPoolExecutor(max_workers=prefetch_workers) as executor:
                    for chunk, batch in zip(
                        chunks,
                        executor.map(lambda chunk: preprocess_selected_chunk(wsi_path=wsi_path, chunk=chunk, args=args), chunks),
                    ):
                        q.put((chunk, batch))
        except Exception as exc:
            q.put(exc)
        finally:
            q.put(sentinel)

    worker = threading.Thread(target=producer, daemon=True)
    worker.start()

    while True:
        item = q.get()
        if item is sentinel:
            break
        if isinstance(item, Exception):
            raise item
        yield item


class ACLModel:
    def __init__(self, model_path: Path, device_id: int = 0) -> None:
        self.model_path = model_path
        self.device_id = device_id
        self.model_id = None
        self.model_desc = None
        self.context = None
        self.stream = None
        self.input_size = 0
        self.output_size = 0
        self.batch_size = 1

    @staticmethod
    def _check(ret) -> None:
        if isinstance(ret, tuple):
            ret = ret[-1]
        if ret != 0:
            raise RuntimeError(f"ACL error: {ret}")

    def __enter__(self) -> "ACLModel":
        self._check(acl.init())
        self._check(acl.rt.set_device(self.device_id))
        self.context, ret = acl.rt.create_context(self.device_id)
        self._check(ret)
        self.stream, ret = acl.rt.create_stream()
        self._check(ret)
        self.model_id, ret = acl.mdl.load_from_file(str(self.model_path))
        self._check(ret)
        self.model_desc = acl.mdl.create_desc()
        self._check(acl.mdl.get_desc(self.model_desc, self.model_id))
        self.input_size = acl.mdl.get_input_size_by_index(self.model_desc, 0)
        self.output_size = acl.mdl.get_output_size_by_index(self.model_desc, 0)
        item_size = 3 * 224 * 224 * 4
        self.batch_size = max(1, int(round(self.input_size / item_size)))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.model_desc is not None:
            acl.mdl.destroy_desc(self.model_desc)
        if self.model_id is not None:
            acl.mdl.unload(self.model_id)
        if self.stream is not None:
            acl.rt.destroy_stream(self.stream)
        if self.context is not None:
            acl.rt.destroy_context(self.context)
        acl.rt.reset_device(self.device_id)
        acl.finalize()

    def infer_batch(self, batch: np.ndarray) -> np.ndarray:
        original_count = int(batch.shape[0])
        if original_count > self.batch_size:
            raise ValueError(f"Input batch {batch.shape[0]} exceeds model batch {self.batch_size}")

        if original_count < self.batch_size:
            pad_count = self.batch_size - original_count
            pad = np.repeat(batch[-1:], pad_count, axis=0)
            batch = np.concatenate([batch, pad], axis=0)

        payload = batch.astype(np.float32, copy=False).tobytes()
        input_device, ret = acl.rt.malloc(self.input_size, ACL_MEM_MALLOC_HUGE_FIRST)
        self._check(ret)
        output_device, ret = acl.rt.malloc(self.output_size, ACL_MEM_MALLOC_HUGE_FIRST)
        self._check(ret)
        output_host, ret = acl.rt.malloc_host(self.output_size)
        self._check(ret)

        input_dataset = acl.mdl.create_dataset()
        output_dataset = acl.mdl.create_dataset()
        input_buffer = acl.create_data_buffer(input_device, self.input_size)
        output_buffer = acl.create_data_buffer(output_device, self.output_size)
        self._check(acl.mdl.add_dataset_buffer(input_dataset, input_buffer))
        self._check(acl.mdl.add_dataset_buffer(output_dataset, output_buffer))

        try:
            self._check(
                acl.rt.memcpy(
                    input_device,
                    self.input_size,
                    acl.util.bytes_to_ptr(payload),
                    len(payload),
                    ACL_MEMCPY_HOST_TO_DEVICE,
                )
            )
            self._check(acl.mdl.execute(self.model_id, input_dataset, output_dataset))
            self._check(
                acl.rt.memcpy(
                    output_host,
                    self.output_size,
                    output_device,
                    self.output_size,
                    ACL_MEMCPY_DEVICE_TO_HOST,
                )
            )
            output_bytes = ctypes.string_at(output_host, self.output_size)
        finally:
            acl.destroy_data_buffer(input_buffer)
            acl.destroy_data_buffer(output_buffer)
            acl.mdl.destroy_dataset(input_dataset)
            acl.mdl.destroy_dataset(output_dataset)
            acl.rt.free(input_device)
            acl.rt.free(output_device)
            acl.rt.free_host(output_host)

        output = np.frombuffer(output_bytes, dtype=np.float32).reshape(self.batch_size, -1).copy()
        return output[:original_count]


def compute_strategy(prob_mat: np.ndarray, args: argparse.Namespace) -> Dict[str, object]:
    mean_scores = prob_mat.mean(axis=0)
    mean_label = CLASS_NAMES[int(np.argmax(mean_scores))]

    topk_scores: Dict[str, float] = {}
    evidence_counts: Dict[str, int] = {}
    for idx, class_name in enumerate(CLASS_NAMES):
        class_probs = prob_mat[:, idx]
        k = min(args.top_k, len(class_probs))
        top_vals = np.sort(class_probs)[-k:] if k > 0 else np.asarray([], dtype=np.float32)
        topk_scores[class_name] = float(top_vals.mean()) if k > 0 else 0.0
        if class_name in LESION_CLASSES:
            evidence_counts[class_name] = int(np.sum(class_probs >= args.confidence_threshold))
        else:
            evidence_counts[class_name] = 0

    topk_vector = np.asarray([topk_scores[name] for name in CLASS_NAMES], dtype=np.float32)
    topk_label = CLASS_NAMES[int(np.argmax(topk_vector))]

    lesion_candidates = [
        name
        for name in LESION_CLASSES
        if topk_scores[name] >= args.lesion_threshold and evidence_counts[name] >= args.min_evidence_patches
    ]
    if lesion_candidates:
        final_label = max(lesion_candidates, key=lambda name: (topk_scores[name], evidence_counts[name]))
        final_scores = topk_vector
        lesion_priority_label = final_label
    else:
        final_label = mean_label
        final_scores = mean_scores
        lesion_priority_label = mean_label

    sorted_scores = np.sort(final_scores)[::-1]
    top1_probability = float(np.max(final_scores))
    top2_probability = float(sorted_scores[1]) if len(sorted_scores) > 1 else 0.0
    margin = top1_probability - top2_probability

    if final_label in LESION_CLASSES:
        evidence_score = min(evidence_counts[final_label] / float(args.min_evidence_patches), 1.0)
    else:
        evidence_score = 0.0

    stability_count = sum(
        [
            1 if mean_label == final_label else 0,
            1 if topk_label == final_label else 0,
            1 if lesion_priority_label == final_label else 0,
        ]
    )
    stability_score = stability_count / 3.0
    enhanced_confidence = (
        0.40 * top1_probability
        + 0.20 * margin
        + 0.25 * evidence_score
        + 0.15 * stability_score
    )

    return {
        "pred_mean": mean_label,
        "pred_classwise_topk_mean": topk_label,
        "pred_lesion_priority_topk": lesion_priority_label,
        "pred_final": final_label,
        "top1_probability": top1_probability,
        "top2_probability": top2_probability,
        "margin": margin,
        "evidence_score": evidence_score,
        "stability_score": stability_score,
        "enhanced_confidence": enhanced_confidence,
        "evidence_counts": evidence_counts,
        "topk_scores": topk_scores,
        "mean_scores": {name: float(mean_scores[idx]) for idx, name in enumerate(CLASS_NAMES)},
    }


def prepare_slide_payload(
    wsi_path: Path,
    xml_dir: Path | None,
    args: argparse.Namespace,
    candidate_budget: int,
    infer_budget: int,
) -> Dict[str, object]:
    slide_id = wsi_path.stem
    gt_label = ""
    if xml_dir:
        xml_path = xml_dir / f"{slide_id}.xml"
        if xml_path.exists():
            gt_label = derive_wsi_gt_label(parse_wsi_regions(xml_path))

    t_extract = time.time()
    slide = openslide.OpenSlide(str(wsi_path))
    try:
        candidates, visited, coarse_candidates_count, refined_reads = collect_candidates(
            slide=slide,
            wsi_path=wsi_path,
            args=args,
            candidate_budget=candidate_budget,
        )
    finally:
        slide.close()

    selected = select_for_inference_adaptive(candidates, infer_budget=infer_budget, args=args)
    cached_selected = sum(1 for item in selected if "cached_rgb" in item)
    extract_sec = time.time() - t_extract
    return {
        "wsi_path": wsi_path,
        "slide_id": slide_id,
        "gt_label": gt_label,
        "candidates": candidates,
        "selected": selected,
        "visited_candidates": visited,
        "coarse_candidates": coarse_candidates_count,
        "refined_reads": refined_reads,
        "cached_selected": cached_selected,
        "extract_sec": extract_sec,
    }


def iter_prepared_slides(
    wsi_paths: Sequence[Path],
    xml_dir: Path | None,
    args: argparse.Namespace,
    candidate_budget: int,
    infer_budget: int,
):
    slide_workers = max(0, int(args.slide_workers))
    prefetch_depth = max(1, int(args.slide_prefetch_depth)) if args.slide_prefetch_depth > 0 else max(1, slide_workers)
    if slide_workers <= 0:
        for wsi_path in wsi_paths:
            yield prepare_slide_payload(
                wsi_path=wsi_path,
                xml_dir=xml_dir,
                args=args,
                candidate_budget=candidate_budget,
                infer_budget=infer_budget,
            )
        return

    submit_depth = max(slide_workers, prefetch_depth)
    next_idx = 0
    inflight = deque()
    with ThreadPoolExecutor(max_workers=slide_workers) as executor:
        while next_idx < len(wsi_paths) and len(inflight) < submit_depth:
            wsi_path = wsi_paths[next_idx]
            future = executor.submit(
                prepare_slide_payload,
                wsi_path,
                xml_dir,
                args,
                candidate_budget,
                infer_budget,
            )
            inflight.append((next_idx, future))
            next_idx += 1

        while inflight:
            _, future = inflight.popleft()
            yield future.result()
            if next_idx < len(wsi_paths):
                wsi_path = wsi_paths[next_idx]
                future = executor.submit(
                    prepare_slide_payload,
                    wsi_path,
                    xml_dir,
                    args,
                    candidate_budget,
                    infer_budget,
                )
                inflight.append((next_idx, future))
                next_idx += 1


def main() -> None:
    args = parse_args()
    candidate_default, infer_default = profile_defaults(args.profile)
    candidate_budget = args.candidate_budget if args.candidate_budget > 0 else candidate_default
    infer_budget = args.infer_budget if args.infer_budget > 0 else infer_default
    _ = parse_batch_grid(args.batch_size_grid)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wsi_paths = sorted(Path(args.wsi_dir).glob(args.wsi_glob))
    if not wsi_paths:
        raise FileNotFoundError(f"No WSI matched {args.wsi_glob} in {args.wsi_dir}")

    xml_dir = Path(args.xml_dir) if args.xml_dir else None
    patch_rows: List[Dict[str, object]] = []
    wsi_rows: List[Dict[str, object]] = []
    latency_rows: List[Dict[str, object]] = []
    t_batch_start = time.time()

    with ACLModel(Path(args.om_path), device_id=args.device_id) as model:
        for prepared in iter_prepared_slides(
            wsi_paths=wsi_paths,
            xml_dir=xml_dir,
            args=args,
            candidate_budget=candidate_budget,
            infer_budget=infer_budget,
        ):
            t_slide_start = time.time()
            slide_id = str(prepared["slide_id"])
            wsi_path = Path(prepared["wsi_path"])
            gt_label = str(prepared["gt_label"])
            candidates = prepared["candidates"]
            selected = prepared["selected"]
            visited = int(prepared["visited_candidates"])
            coarse_candidates_count = int(prepared["coarse_candidates"])
            refined_reads = int(prepared["refined_reads"])
            cached_selected = int(prepared["cached_selected"])
            extract_sec = float(prepared["extract_sec"])
            t_infer = time.time()
            all_probs: List[np.ndarray] = []
            per_patch_batches: List[float] = []
            for chunk, batch in iter_preprocessed_chunks(
                wsi_path=wsi_path,
                selected=selected,
                args=args,
                chunk_size=model.batch_size,
                prefetch_depth=args.prefetch_depth,
            ):
                t_batch = time.time()
                probs = model.infer_batch(batch)
                batch_sec = time.time() - t_batch
                per_patch_ms = (batch_sec / len(chunk)) * 1000.0
                per_patch_batches.append(per_patch_ms)

                for idx, item in enumerate(chunk):
                    pred_idx = int(np.argmax(probs[idx]))
                    all_probs.append(probs[idx])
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
                        "coarse_pixel_mean": float(item["coarse_pixel_mean"]),
                        "coarse_pixel_var": float(item["coarse_pixel_var"]),
                        "coarse_score": float(item["coarse_score"]),
                        "tissue_ratio": float(item["tissue_ratio"]),
                        "pixel_mean": float(item["pixel_mean"]),
                        "pixel_var": float(item["pixel_var"]),
                        "score": float(item["score"]),
                    }
                    for cidx, cname in enumerate(CLASS_NAMES):
                        row[f"prob_{cname}"] = float(probs[idx, cidx])
                    patch_rows.append(row)

            infer_sec = time.time() - t_infer
            total_sec = extract_sec + infer_sec

            if all_probs:
                prob_mat = np.stack(all_probs, axis=0)
                strategy = compute_strategy(prob_mat, args)
            else:
                strategy = {
                    "pred_mean": "Normal",
                    "pred_classwise_topk_mean": "Normal",
                    "pred_lesion_priority_topk": "Normal",
                    "pred_final": "Normal",
                    "top1_probability": 1.0,
                    "top2_probability": 0.0,
                    "margin": 1.0,
                    "evidence_score": 0.0,
                    "stability_score": 1.0,
                    "enhanced_confidence": 0.75,
                    "evidence_counts": {name: 0 for name in CLASS_NAMES},
                    "topk_scores": {name: 0.0 for name in CLASS_NAMES},
                    "mean_scores": {name: 0.0 for name in CLASS_NAMES},
                }

            wsi_row = {
                "profile": args.profile,
                "slide_id": slide_id,
                "wsi_path": str(wsi_path),
                "gt_label": gt_label,
                "num_candidates": len(candidates),
                "visited_candidates": visited,
                "coarse_candidates": coarse_candidates_count,
                "refined_reads": refined_reads,
                "cached_selected": cached_selected,
                "num_patches": len(all_probs),
                "extract_sec": extract_sec,
                "infer_sec": infer_sec,
                "total_sec": total_sec,
                "throughput_patch_per_sec": (len(all_probs) / infer_sec) if infer_sec > 0 else 0.0,
                "om_batch_size": model.batch_size,
            }
            wsi_row.update(strategy)
            wsi_rows.append(wsi_row)
            latency_rows.append(
                {
                    "slide_id": slide_id,
                    "num_candidates": len(candidates),
                    "coarse_candidates": coarse_candidates_count,
                    "refined_reads": refined_reads,
                    "cached_selected": cached_selected,
                    "num_patches": len(all_probs),
                    "extract_sec": extract_sec,
                    "infer_sec": infer_sec,
                    "total_sec": total_sec,
                    "throughput_patch_per_sec": (len(all_probs) / infer_sec) if infer_sec > 0 else 0.0,
                    "om_batch_size": model.batch_size,
                    "avg_model_ms_per_patch": float(np.mean(per_patch_batches)) if per_patch_batches else 0.0,
                }
            )
            print(
                f"[{args.profile}] [{slide_id}] candidates={len(candidates)} patches={len(all_probs)} "
                f"final={wsi_row['pred_final']} conf={wsi_row['enhanced_confidence']:.4f} total={total_sec:.2f}s"
            )

    batch_wall_sec = time.time() - t_batch_start
    patch_df = pd.DataFrame(patch_rows)
    wsi_df = pd.DataFrame(wsi_rows)
    lat_df = pd.DataFrame(latency_rows)
    patch_df.to_csv(out_dir / f"patch_predictions_{args.profile}.csv", index=False)
    wsi_df.to_csv(out_dir / f"wsi_predictions_{args.profile}.csv", index=False)
    lat_df.to_csv(out_dir / f"wsi_latency_{args.profile}.csv", index=False)

    summary = {
        "profile": args.profile,
        "om_path": str(args.om_path),
        "num_wsi": int(len(wsi_df)),
        "prediction_distribution": wsi_df["pred_final"].value_counts().to_dict() if not wsi_df.empty else {},
        "mean_enhanced_confidence": float(wsi_df["enhanced_confidence"].mean()) if not wsi_df.empty else None,
        "mean_total_sec": float(lat_df["total_sec"].mean()) if not lat_df.empty else None,
        "p95_total_sec": float(lat_df["total_sec"].quantile(0.95)) if not lat_df.empty else None,
        "mean_infer_sec": float(lat_df["infer_sec"].mean()) if not lat_df.empty else None,
        "batch_wall_sec": float(batch_wall_sec),
        "batch_wsi_per_sec": float(len(wsi_df) / batch_wall_sec) if batch_wall_sec > 0 else None,
        "mean_throughput_patch_per_sec": float(lat_df["throughput_patch_per_sec"].mean()) if not lat_df.empty else None,
        "mean_avg_model_ms_per_patch": float(lat_df["avg_model_ms_per_patch"].mean()) if not lat_df.empty else None,
        "strategy": {
            "top_k": args.top_k,
            "confidence_threshold": args.confidence_threshold,
            "lesion_threshold": args.lesion_threshold,
            "min_evidence_patches": args.min_evidence_patches,
        },
        "budgets": {
            "candidate_budget": candidate_budget,
            "infer_budget": infer_budget,
        },
        "pipeline": {
            "slide_workers": int(args.slide_workers),
            "slide_prefetch_depth": int(args.slide_prefetch_depth),
        },
        "om_batch_size": int(wsi_df["om_batch_size"].iloc[0]) if not wsi_df.empty else None,
    }
    (out_dir / f"wsi_metrics_{args.profile}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
