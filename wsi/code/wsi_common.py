from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import timm
import torch
from PIL import Image
from shapely.geometry import Polygon
from torchvision import transforms


CLASS_NAMES = ["Benign", "InSitu", "Invasive", "Normal"]
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
INDEX_TO_CLASS = {idx: name for name, idx in CLASS_TO_INDEX.items()}
SEVERITY = {"Normal": 0, "Benign": 1, "InSitu": 2, "Invasive": 3}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"


@dataclass
class RegionAnnotation:
    region_id: str
    label: str
    raw_label: str
    polygon: Polygon


def normalize_label(raw: str) -> Optional[str]:
    if raw is None:
        return None
    text = raw.strip().lower().replace("_", " ").replace("-", " ")
    text = re.sub(r"\s+", " ", text)
    if not text:
        return None
    if "invasive" in text:
        return "Invasive"
    if "in situ" in text or "insitu" in text:
        return "InSitu"
    if "benign" in text:
        return "Benign"
    if "normal" in text:
        return "Normal"
    return None


def choose_highest_severity(labels: Sequence[str]) -> Optional[str]:
    valid = [label for label in labels if label in SEVERITY]
    if not valid:
        return None
    return max(valid, key=lambda item: SEVERITY[item])


def derive_wsi_gt_label(regions: Sequence[RegionAnnotation]) -> str:
    labels = [item.label for item in regions]
    chosen = choose_highest_severity(labels)
    return chosen if chosen is not None else "Normal"


def parse_wsi_regions(xml_path: Path) -> List[RegionAnnotation]:
    if not xml_path.exists():
        return []

    tree = ET.parse(xml_path)
    root = tree.getroot()
    regions: List[RegionAnnotation] = []

    for region in root.findall(".//Region"):
        raw_label = ""
        attrs_parent = region.find("Attributes")
        if attrs_parent is not None:
            for attr in attrs_parent.findall("Attribute"):
                value = (attr.attrib.get("Value") or "").strip()
                if value:
                    raw_label = value
                    break
        if not raw_label:
            raw_label = (region.attrib.get("Text") or "").strip()

        label = normalize_label(raw_label)
        if label is None:
            continue

        vertices_parent = region.find("Vertices")
        if vertices_parent is None:
            continue

        points: List[Tuple[float, float]] = []
        for vertex in vertices_parent.findall("Vertex"):
            x = vertex.attrib.get("X")
            y = vertex.attrib.get("Y")
            if x is None or y is None:
                continue
            points.append((float(x), float(y)))

        if len(points) < 3:
            continue

        polygon = Polygon(points)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if polygon.is_empty or polygon.area <= 0:
            continue

        regions.append(
            RegionAnnotation(
                region_id=str(region.attrib.get("Id", "")),
                label=label,
                raw_label=raw_label,
                polygon=polygon,
            )
        )

    return regions


def resolve_device(requested: str) -> torch.device:
    req = requested.strip().lower()
    if req.startswith("cuda"):
        if torch.cuda.is_available():
            return torch.device(req)
        return torch.device("cpu")
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(req)


def build_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def auto_find_uni_weights(search_root: Optional[Path] = None) -> Path:
    if search_root is None:
        direct = DEFAULT_MODEL_DIR / "pytorch_model.bin"
        if direct.exists():
            return direct
        search_root = DEFAULT_MODEL_DIR

    direct = search_root / "pytorch_model.bin"
    if direct.exists():
        return direct

    if not search_root.exists():
        raise FileNotFoundError(f"UNI directory does not exist: {search_root}")

    candidates = [item for item in search_root.iterdir() if item.is_file()]
    if not candidates:
        raise FileNotFoundError(f"No UNI weight files found in: {search_root}")

    candidates.sort(key=lambda item: item.stat().st_size, reverse=True)
    return candidates[0]


def _unwrap_state_dict(payload: object) -> Dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        if "state_dict" in payload and isinstance(payload["state_dict"], dict):
            payload = payload["state_dict"]
        if all(isinstance(key, str) for key in payload.keys()):
            state_dict = dict(payload)
            if all(key.startswith("module.") for key in state_dict.keys()):
                state_dict = {key[len("module.") :]: value for key, value in state_dict.items()}
            return state_dict
    raise ValueError("Unsupported UNI checkpoint format")


def load_uni_model(weights_path: Path, device: torch.device) -> torch.nn.Module:
    model = timm.create_model(
        "vit_large_patch16_224",
        img_size=224,
        patch_size=16,
        init_values=1e-5,
        num_classes=0,
        dynamic_img_size=True,
        weight_init='skip',
    )
    payload = torch.load(weights_path, map_location="cpu")
    state_dict = _unwrap_state_dict(payload)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if len(state_dict) == 0:
        raise RuntimeError("Loaded UNI state_dict is empty")
    if len(missing) > 16:
        raise RuntimeError(f"Too many missing keys when loading UNI: {missing[:16]}")
    if len(unexpected) > 16:
        raise RuntimeError(f"Too many unexpected keys when loading UNI: {unexpected[:16]}")
    model.to(device)
    model.eval()
    return model


class FeatureMLP(torch.nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def patch_quality_metrics(rgb: np.ndarray, white_thresh: float) -> Dict[str, float]:
    gray = rgb.mean(axis=2)
    pixel_mean = float(gray.mean())
    pixel_var = float(gray.var())
    tissue_ratio = float((gray < white_thresh).mean())
    return {
        "pixel_mean": pixel_mean,
        "pixel_var": pixel_var,
        "tissue_ratio": tissue_ratio,
    }


def pil_to_rgb_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def softmax_numpy(logits: np.ndarray) -> np.ndarray:
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / np.sum(exp, axis=1, keepdims=True)
