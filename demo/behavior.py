"""Run the six-class YOLOv8n detector on frames submitted to localhost."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

MODEL = Path(__file__).resolve().parents[1] / "models/behavior6/pig_behavior_yolov8n.pt"
CLASSES = ("lying", "standing", "moving", "eating", "drinking", "exploring")


@lru_cache(maxsize=1)
def detector():
    model = YOLO(str(MODEL))
    if tuple(model.names[i] for i in range(len(model.names))) != CLASSES:
        raise ValueError("Unexpected behavior checkpoint")
    return model


def predict_frame(frame):
    result = detector().predict(
        frame, imgsz=960, conf=0.25, iou=0.7, agnostic_nms=True,
        device=0 if torch.cuda.is_available() else "cpu", verbose=False,
    )[0]
    # Normalized coordinates keep overlays aligned at any display size.
    boxes = result.boxes.cpu()
    return [
        [int(label), round(float(score), 4), *[round(x, 5) for x in rect]]
        for label, score, rect in zip(boxes.cls, boxes.conf, boxes.xyxyn.tolist())
    ]


def decode_frame(raw):
    with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
        if max(image.size) > 1920:
            raise ValueError("Frame too large")
        return np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
