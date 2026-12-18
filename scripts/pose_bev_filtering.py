"""Filter unreliable image detections before multi-camera tracking."""
from collections import Counter
from itertools import combinations

import cv2
import numpy as np

from pig_pose_yolov8 import pose_visibility
from pose_bev_common import box_iou, pairs

MIN_BOX_SCORE = .45
MIN_VISIBLE_JOINTS = 4
SUPPORT_GATE = .055


def inside_ignored_region(point, polygons):
    x, y = map(float, point)
    return any(cv2.pointPolygonTest(poly, (x, y), False) >= 0 for poly in polygons)


def geometry(detection):
    box = np.asarray(detection["bbox"], dtype=float)
    size = box[2:] - box[:2]
    diagonal = np.linalg.norm(size)
    points = detection["points"]
    xy = np.full((17, 2), np.nan)
    if points is not None:
        pad = .05 * diagonal
        visible = (pose_visibility(points) & (points[:, :2] >= box[:2] - pad).all(axis=1)
                   & (points[:, :2] <= box[2:] + pad).all(axis=1))
        xy[visible] = points[visible, :2]
    return box, float(np.prod(size)), diagonal, xy


def covers_group(item, others):
    detection, box, area, _, _ = item
    children = []
    for child, bounds, child_area, _, joints in others:
        if child_area >= .6 * area or child["score"] < detection["score"] + .05:
            continue
        visible = np.isfinite(joints[:, 0]).sum()
        if visible < (MIN_VISIBLE_JOINTS if child["score"] < MIN_BOX_SCORE else 3):
            continue
        intersection = np.maximum(0, np.minimum(box[2:], bounds[2:]) - np.maximum(box[:2], bounds[:2]))
        if np.prod(intersection) >= .8 * child_area:
            children.append(bounds)
    return any(box_iou(a, b) <= .25 for a, b in combinations(children, 2))


def repeats_pose(item, prior):
    _, box, _, scale, pose = item
    _, other_box, _, other_scale, other_pose = prior
    if box_iou(box, other_box) < .3:
        return False
    common = np.isfinite(pose[:, 0]) & np.isfinite(other_pose[:, 0])
    if common.sum() < 4:
        return False
    separation = np.linalg.norm(pose[common] - other_pose[common], axis=1)
    return np.median(separation) <= .12 * min(scale, other_scale)


def add_supplemental_detections(primary, supplemental, bounds, *, source="crop", max_area=np.inf):
    """Add crop observations that are neither clipped nor already covered."""
    lower, upper = np.asarray(bounds[:2]) + 2, np.asarray(bounds[2:]) - 2
    merged = list(primary)
    for detection in sorted(supplemental, key=lambda row: -row["score"]):
        box = np.asarray(detection["bbox"], dtype=float)
        if np.any(box[:2] < lower) or np.any(box[2:] > upper) or np.any(box[2:] <= box[:2]):
            continue
        area = np.prod(box[2:] - box[:2])
        if area > max_area:
            continue
        candidate = dict(detection, supplemental=True, supplemental_source=source)
        for index, existing in enumerate(merged):
            prior = np.asarray(existing["bbox"], dtype=float)
            overlap = np.maximum(0, np.minimum(box[2:], prior[2:]) - np.maximum(box[:2], prior[:2]))
            iou = box_iou(box, prior)
            if np.prod(overlap) >= .85 * area or iou >= .55:
                if iou >= .65 and existing.get("supplemental") and (
                    np.isfinite(geometry(existing)[3][:, 0]).sum() < MIN_VISIBLE_JOINTS
                    <= np.isfinite(geometry(candidate)[3][:, 0]).sum()
                ):
                    merged[index] = candidate
                break
        else:
            merged.append(candidate)
    return merged


def filter_pose_detections(detections, polygons):
    candidates, rejected = [], Counter()
    for detection in detections:
        box, area, scale, pose = geometry(detection)
        if np.any(box[2:] <= box[:2]) or not np.isfinite(box).all():
            rejected["invalid_box"] += 1
            continue
        visible = pose[np.isfinite(pose[:, 0])]
        center = (box[:2] + box[2:]) / 2
        if inside_ignored_region(center, polygons) and (
            len(visible) < 3 or inside_ignored_region(np.median(visible, axis=0), polygons)
        ):
            rejected["outside_pen"] += 1
            continue
        candidates.append((detection, box, area, scale, pose))

    individuals, weak = [], []
    for item in candidates:
        detection, _, _, _, pose = item
        if covers_group(item, candidates):
            rejected["group_box"] += 1
        elif (detection["score"] < MIN_BOX_SCORE or detection.get("supplemental")) and (
            np.isfinite(pose[:, 0]).sum() < MIN_VISIBLE_JOINTS
        ):
            rejected["weak_pose"] += 1
            if detection.get("supplemental") and detection["score"] >= .30 and (
                np.isfinite(pose[:, 0]).any() or detection["score"] >= MIN_BOX_SCORE
            ):
                weak.append(detection)
        else:
            individuals.append(item)
    kept = []
    for item in sorted(individuals, key=lambda item: -item[0]["score"]):
        if any(repeats_pose(item, prior) for prior in kept):
            rejected["duplicate_pose"] += 1
        else:
            kept.append(item)
    return [item[0] for item in kept], weak, dict(rejected)


def supported_weak_observations(accepted, weak, opposite, divider, *, reliable_witnesses_only=False):
    """Return weak indices whose only close counterpart is a reliable pose."""
    def reliable(row):
        return row["confidence"] >= .50 and row["anchor"] in ("feet", "trunk")

    if reliable_witnesses_only:
        opposite = [row for row in opposite if reliable(row)]
    candidates = accepted + weak
    return [
        i - len(accepted) for i, j, _ in pairs(candidates, opposite, SUPPORT_GATE, divider)
        if i >= len(accepted) and reliable(opposite[j])
    ]
