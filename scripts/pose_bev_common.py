"""Shared video, projection and matching utilities for the pose BEV pipeline."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def project(matrix, points):
    xy = np.asarray(points, dtype=float).reshape(-1, 2)
    homogeneous = np.column_stack((xy, np.ones(len(xy)))) @ np.asarray(matrix).T
    result = np.full((len(xy), 2), np.nan)
    valid = np.isfinite(homogeneous).all(axis=1) & (abs(homogeneous[:, 2]) > 1e-9)
    result[valid] = homogeneous[valid, :2] / homogeneous[valid, 2, None]
    return result


def box_iou(first, second):
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    overlap = max(0., right - left) * max(0., bottom - top)
    area_first = max(0., first[2] - first[0]) * max(0., first[3] - first[1])
    area_second = max(0., second[2] - second[0]) * max(0., second[3] - second[1])
    union = area_first + area_second - overlap
    return overlap / union if union else 0.


def pairs(front, back, gate, divider=None):
    """Match unambiguous mutual nearest neighbors within the same pen."""
    if not front or not back:
        return []
    a = np.array([[row["x"], row["y"]] for row in front])
    b = np.array([[row["x"], row["y"]] for row in back])
    distances = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    if divider is not None:
        different_pens = (a[:, 0] < divider)[:, None] != (b[:, 0] < divider)[None, :]
        distances[different_pens] = np.inf
    matches = []
    for i, row in enumerate(distances):
        j = int(row.argmin())
        distance = row[j]
        column = distances[:, j]
        if distance > gate or int(column.argmin()) != i:
            continue
        nearest_row, nearest_column = np.sort(row), np.sort(column)
        if (len(row) > 1 and nearest_row[1] - distance < gate * .2
                or len(column) > 1 and nearest_column[1] - distance < gate * .2):
            continue
        matches.append((i, j, float(distance)))
    return matches


class SequentialFrames:
    """Read sampled frames while decoding consecutive frames forward."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.next_index = 0
        self.started = False
        if not self.cap.isOpened() or self.fps <= 0:
            self.cap.release()
            raise ValueError(f"Cannot open video: {path}")

    def read(self, seconds):
        target = int(round(seconds * self.fps))
        if not self.started or target < self.next_index:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            self.next_index = target
            self.started = True
        while self.next_index < target:
            if not self.cap.grab():
                raise ValueError("Video ended before requested time")
            self.next_index += 1
        ok, image = self.cap.read()
        self.next_index += 1
        if not ok:
            raise ValueError("Cannot decode requested frame")
        return image

    def close(self):
        self.cap.release()
