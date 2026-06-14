import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from train_bach_uni import CLASS_NAMES, FeatureMLP, build_transform, load_uni_model, resolve_device


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"


def parse_args():
    parser = argparse.ArgumentParser(description="Predict a single BACH image with UNI + best_classifier.pt")
    parser.add_argument("--image-path", required=True)
    parser.add_argument("--weights-path", default=str(DEFAULT_MODEL_DIR / "pytorch_model.bin"))
    parser.add_argument("--classifier-path", default=str(DEFAULT_MODEL_DIR / "best_classifier.pt"))
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    transform = build_transform()

    checkpoint = torch.load(args.classifier_path, map_location="cpu")
    feature_extractor = load_uni_model(Path(args.weights_path), device)
    classifier = FeatureMLP(
        input_dim=checkpoint["feature_dim"],
        hidden_dim=checkpoint["config"]["hidden_dim"],
        num_classes=len(CLASS_NAMES),
        dropout=checkpoint["config"]["dropout"],
    )
    classifier.load_state_dict(checkpoint["state_dict"])
    classifier.to(device).eval()

    scaler_mean = np.array(checkpoint["scaler_mean"], dtype=np.float32)
    scaler_scale = np.array(checkpoint["scaler_scale"], dtype=np.float32)

    image = Image.open(args.image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        feature = feature_extractor(tensor).detach().cpu().numpy()
        normalized = (feature - scaler_mean) / scaler_scale
        logits = classifier(torch.tensor(normalized, dtype=torch.float32).to(device)).detach().cpu()
        probabilities = torch.softmax(logits, dim=1).numpy()[0]

    prediction_index = int(np.argmax(probabilities))
    output = {
        "image_path": args.image_path,
        "predicted_label": CLASS_NAMES[prediction_index],
        "probabilities": {name: float(probabilities[index]) for index, name in enumerate(CLASS_NAMES)},
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
