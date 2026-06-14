from __future__ import annotations

import argparse
import ctypes
import json
import time
from pathlib import Path

import acl
import numpy as np
from PIL import Image


CLASS_NAMES = ["Benign", "InSitu", "Invasive", "Normal"]
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"

ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2


def parse_args():
    parser = argparse.ArgumentParser(description="Predict a single BACH image with Photos OM model")
    parser.add_argument("--image-path", required=True)
    parser.add_argument("--om-path", default=str(DEFAULT_MODEL_DIR / "bach_photos_uni_mlp.om"))
    parser.add_argument("--device-id", type=int, default=0)
    return parser.parse_args()


def preprocess_image(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize((224, 224))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    arr = (arr - mean) / std
    return arr.astype(np.float32)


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

    def infer_one(self, array_chw: np.ndarray) -> np.ndarray:
        batch = np.expand_dims(array_chw, axis=0).astype(np.float32, copy=False)
        payload = batch.tobytes()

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

        return np.frombuffer(output_bytes, dtype=np.float32).reshape(1, -1)[0].copy()


def main() -> None:
    args = parse_args()
    image_array = preprocess_image(Path(args.image_path))

    with ACLModel(Path(args.om_path), device_id=args.device_id) as model:
        t0 = time.perf_counter()
        probabilities = model.infer_one(image_array)
        latency_ms = (time.perf_counter() - t0) * 1000.0

    pred_idx = int(np.argmax(probabilities))
    output = {
        "image_path": args.image_path,
        "om_path": args.om_path,
        "predicted_label": CLASS_NAMES[pred_idx],
        "latency_ms": float(latency_ms),
        "probabilities": {name: float(probabilities[idx]) for idx, name in enumerate(CLASS_NAMES)},
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
