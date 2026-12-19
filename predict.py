import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


def predict(model, path):
    with Image.open(path) as image:
        if image.size != (256, 256):
            raise ValueError(f"{path}: expected 256 × 256")
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    batch = pixels.transpose(2, 0, 1)[None]
    return int(model.run(None, {"input": batch})[0][0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--model", default="model.onnx")
    args = parser.parse_args()
    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    for path in args.images:
        print(path, predict(session, path))
