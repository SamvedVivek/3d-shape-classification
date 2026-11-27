"""Classify images with the saved ensemble.

Usage: python predict.py images.txt
Each line of the input holds 1024 comma separated pixel values from 0 to 1.
"""

import os
import sys

import torch

from train import BASE_DIR, ShapeNet

NAMES = ["sphere", "cube", "tetrahedron"]


def load_models(path):
    models = []
    for state in torch.load(path, map_location="cpu", weights_only=True):
        model = ShapeNet()
        model.load_state_dict(state)
        models.append(model)
    return models


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with open(sys.argv[1]) as f:
        rows = [[float(v) for v in line.split(",")] for line in f if line.strip()]
    x = torch.tensor(rows, dtype=torch.float32)
    models = load_models(os.path.join(BASE_DIR, "saved_models.pt"))
    probs = torch.stack([m.predict_proba(x) for m in models]).mean(dim=0)
    for i, p in enumerate(probs):
        best = int(p.argmax())
        print(f"image {i}: {NAMES[best]} ({p[best].item():.4f})")


if __name__ == "__main__":
    main()
