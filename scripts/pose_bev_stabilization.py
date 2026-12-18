"""Stabilize BEV positions after association, independently for each track."""
from collections import deque
from dataclasses import dataclass, field
from math import nextafter

import numpy as np


DEADBAND = .003
STATIONARY_MAX_STEP = .004
MOTION_THRESHOLD = .014
BOX_MOTION_THRESHOLD = .06
PAIR_OFFSET_LIMIT = .07


def coordinates(row):
    return np.array([row["x"], row["y"]], dtype=float)


@dataclass
class PositionFilter:
    displayed: np.ndarray
    previous_target: np.ndarray
    last_seen: int
    recent_views: deque = field(default_factory=lambda: deque(maxlen=2))
    pair_offsets: deque = field(default_factory=lambda: deque(maxlen=5))
    last_pair: int = -1
    last_pair_position: np.ndarray | None = None


class BEVStabilizer:
    """Suppress noise and camera handoff jumps while following supported movement."""

    def __init__(self, divider=.5):
        self.divider = divider
        self.tracks = {}

    @staticmethod
    def _camera_motion(members, previous_views, direction):
        moving = 0
        for camera, row in members.items():
            previous = previous_views.get(camera)
            if previous is None or previous["local_id"] != row["local_id"]:
                continue
            box = np.asarray(row["bbox"], dtype=float)
            earlier = np.asarray(previous["bbox"], dtype=float)
            centre_step = (box[:2] + box[2:] - earlier[:2] - earlier[2:]) * .5
            scale = np.linalg.norm((box[2:] - box[:2] + earlier[2:] - earlier[:2]) * .5)
            ground_step = coordinates(row) - coordinates(previous)
            if (np.linalg.norm(centre_step) >= BOX_MOTION_THRESHOLD * scale
                    and np.dot(ground_step, direction) >= DEADBAND):
                moving += 1
        return moving

    @staticmethod
    def _align_camera(state, sample, members, raw):
        if len(members) == 2:
            offset = (coordinates(members["A"]) - coordinates(members["B"])) * .5
            if np.linalg.norm(offset) <= PAIR_OFFSET_LIMIT:
                state.pair_offsets.append(offset)
                state.last_pair, state.last_pair_position = sample, raw
            return raw

        if not state.pair_offsets:
            return raw
        offset = np.median(state.pair_offsets, axis=0)
        sign = -1 if "A" in members else 1
        distance_from_pair = np.linalg.norm(raw + sign * offset - state.last_pair_position)
        if distance_from_pair > .16:
            return raw
        # A recent pair estimates the camera-specific offset near this location.
        age = max(0, sample - state.last_pair - 6)
        weight = 1 / (1 + age / 20)
        weight *= np.clip((.16 - distance_from_pair) / .08, 0, 1)
        return raw + sign * weight * offset

    def update(self, track_id, sample, members, raw_position):
        raw = np.asarray(raw_position, dtype=float)
        state = self.tracks.get(track_id)
        if state is None:
            state = PositionFilter(raw.copy(), raw, sample)
            self.tracks[track_id] = state
            state.recent_views.append((sample, members))
            self._align_camera(state, sample, members, raw)
            return tuple(state.displayed)

        target = self._align_camera(state, sample, members, raw)
        # Association and rendering use the same pen boundary.
        left, right = ((0., nextafter(self.divider, 0.)) if raw[0] < self.divider else (self.divider, 1.))
        target = np.clip(target, [left, 0.], [right, 1.])
        delta = target - state.displayed
        length = np.linalg.norm(delta)
        gap = sample - state.last_seen
        if length >= DEADBAND:
            direction = delta / length
            moving_views = max(
                (self._camera_motion(members, previous, direction)
                 for then, previous in state.recent_views if gap == 1 and sample - then <= 2),
                default=0,
            )
            earlier_delta = state.previous_target - state.displayed
            persists = gap == 1 and np.dot(earlier_delta, direction) >= MOTION_THRESHOLD * .5
            moving = length >= MOTION_THRESHOLD and (moving_views == 2 or (moving_views and persists))
            if moving:
                step = .76 * length
            elif gap >= 4 and length >= .035:
                step = .55 * length
            else:
                step = min(.24 * length, STATIONARY_MAX_STEP)
            state.displayed = np.clip(state.displayed + step * direction, [left, 0.], [right, 1.])
        state.previous_target, state.last_seen = target, sample
        state.recent_views.append((sample, members))
        return tuple(state.displayed)
