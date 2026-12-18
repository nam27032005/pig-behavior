"""Inference and drawing for the trained 17-landmark pig checkpoint."""
import cv2
import numpy as np

from pose_bev_common import ROOT, box_iou

MODEL_DIR = ROOT / "models/yolov8n"
ROIS = {"front": (900, 570, 1900, 1000), "back": (400, 130, 1030, 400)}


def unpack(result, delta=(0, 0)):
    offset = np.asarray(delta)
    boxes = result.boxes.xyxy.cpu().numpy().astype(float) + np.tile(offset, 2)
    scores = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    points = result.keypoints.data.cpu().numpy().astype(float) if result.keypoints is not None else None
    if points is not None:
        points[:, :, :2] += offset
    return [
        {"bbox": box.tolist(), "score": float(score), "label": result.names[int(cls)],
         "points": None if points is None else points[i]}
        for i, (box, score, cls) in enumerate(zip(boxes, scores, classes, strict=True))
    ]


def predict_pose(model, frame, roi=None, *, imgsz=640):
    image = frame
    x, y = 0, 0
    if roi is not None:
        x, y, right, bottom = roi
        image = frame[y:bottom, x:right]
    prediction = model.predict(image, imgsz=imgsz, conf=.25, iou=.7, device="cpu", verbose=False)[0]
    return unpack(prediction, (x, y))


def merge_pose(full, crop):
    detections = []
    for candidate in sorted(full + crop, key=lambda row: -row["score"]):
        if all(box_iou(candidate["bbox"], prior["bbox"]) < .55 for prior in detections):
            detections.append(candidate)
    return detections


def pose_visibility(points, width=1920, height=1080):
    return ((points[:, 2] >= .5) & (points[:, 0] > 0) & (points[:, 0] < width)
            & (points[:, 1] > 0) & (points[:, 1] < height))


def annotate_pose(image, rows, edges):
    overlay = image.copy()
    for row in rows:
        x, y, right, bottom = np.rint(row["bbox"]).astype(int)
        cv2.rectangle(overlay, (x, y), (right, bottom), (75, 213, 188), 2)
        points = row["points"]
        if points is None:
            continue
        visible = pose_visibility(points)
        xy = np.rint(points[:, :2]).astype(int)
        for a, b in edges:
            if visible[a] and visible[b]:
                cv2.line(overlay, tuple(xy[a]), tuple(xy[b]), (0, 191, 255), 3, cv2.LINE_AA)
        for position in xy[visible]:
            cv2.circle(overlay, tuple(position), 4, (114, 244, 255), -1, cv2.LINE_AA)
    return overlay
