"""Estimate a pig's floor position from its body, box and visible hooves."""
from dataclasses import dataclass, field

import numpy as np

from pose_bev_common import project
from pose_bev_filtering import geometry

FLOOR_EDGE_TOLERANCE = .025


def camera_ground_point(image_to_floor, intrinsics):
    """Project the estimated vertical vanishing point onto the floor."""
    plane = np.linalg.solve(intrinsics, np.linalg.inv(image_to_floor))
    vertical = intrinsics @ np.cross(plane[:, 0], plane[:, 1])
    if abs(vertical[2]) <= 1e-9:
        raise ValueError("Camera vertical vanishing point is at infinity")
    nadir, = project(image_to_floor, [vertical[:2] / vertical[2]])
    if not np.isfinite(nadir).all():
        raise ValueError("Invalid camera ground point")
    return nadir


def position_at_floor(body, camera_ground, height_fraction):
    """Move a raised point towards the camera's ground point along the viewing ray."""
    return camera_ground + (1 - height_fraction) * (body - camera_ground)


def weighted_group(indices, coordinates, confidence):
    visible = [i for i in indices if np.isfinite(coordinates[i]).all()]
    if visible:
        return np.average(coordinates[visible], axis=0, weights=confidence[visible] ** 2)
    return None


@dataclass
class FloorProjection:
    matrix: np.ndarray
    ground_point: np.ndarray
    height_fraction: float
    divider: tuple[float, float]
    floor_to_image: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.floor_to_image = np.linalg.inv(self.matrix)

    def to_schematic(self, floor_point):
        x, y = floor_point
        slope, intercept = self.divider
        wall = slope * y + intercept
        # The schematic shows two equal-width pens, with the visible divider at x=0.5.
        x = .5 * x / wall if x < wall else .5 + .5 * (x - wall) / (1 - wall)
        return np.array([x, y])

    def project_detection(self, detection):
        box, _, scale, joints = geometry(detection)
        center = (box[:2] + box[2:]) * .5
        image_points = np.vstack((center, joints))
        floor_points = project(self.matrix, image_points)
        box_point, joint_points = floor_points[0], floor_points[1:]
        if not np.isfinite(box_point).all():
            return None

        anchor = "box"
        body = box_point
        points = detection["points"]
        hoof_center = None
        if points is not None:
            confidences = points[:, 2]
            front = weighted_group((3, 5, 8), joint_points, confidences)
            rear = weighted_group((4, 11, 14), joint_points, confidences)
            if front is not None and rear is not None:
                body = .3 * box_point + .35 * (front + rear)
                anchor = "trunk"
            front = weighted_group((7, 10), joints, confidences)
            rear = weighted_group((13, 16), joints, confidences)
            if front is not None and rear is not None and np.linalg.norm(front - rear) >= .1 * scale:
                front = weighted_group((7, 10), joint_points, confidences)
                rear = weighted_group((13, 16), joint_points, confidences)
                if front is not None and rear is not None:
                    hoof_center = (front + rear) * .5

        position = position_at_floor(body, self.ground_point, self.height_fraction)
        if hoof_center is not None and ((0 <= hoof_center) & (hoof_center <= 1)).all():
            delta = hoof_center - position
            difference = np.linalg.norm(delta)
            if difference <= .16:
                if ((position < 0) | (position > 1)).any():
                    position += .85 * delta
                    anchor = "feet"
                elif difference > 0:
                    position += .35 * min(1, .018 / difference) * delta
                    anchor = "feet"

        if not np.isfinite(position).all() or not -FLOOR_EDGE_TOLERANCE <= position[1] <= 1 + FLOOR_EDGE_TOLERANCE:
            return None
        target = self.to_schematic(position)
        if not ((-FLOOR_EDGE_TOLERANCE <= target) & (target <= 1 + FLOOR_EDGE_TOLERANCE)).all():
            return None
        clipped = np.clip(target, 0, 1)
        return dict(x=float(clipped[0]), y=float(clipped[1]), confidence=detection["score"], anchor=anchor,
                    image_point=project(self.floor_to_image, [position])[0].tolist(),
                    boundary_adjusted=bool((clipped != target).any()))
