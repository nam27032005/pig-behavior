"""Track image detections before associating them on the relative BEV."""
from collections import deque
from dataclasses import dataclass
from math import dist

import numpy as np
from scipy.optimize import linear_sum_assignment

from pig_pose_yolov8 import pose_visibility
from pose_bev_common import box_iou, pairs
from pose_bev_stabilization import BEVStabilizer


@dataclass
class ImageTrack:
    bbox: np.ndarray
    velocity: np.ndarray
    joints: np.ndarray
    last_seen: int
    hits: int


def normalized_pose(detection, box):
    points = detection["points"]
    if points is None:
        return np.full((17, 2), np.nan)
    joints = (points[:, :2] - box[:2]) / (box[2:] - box[:2])
    visible = pose_visibility(points) & ((-.1 <= joints) & (joints <= 1.1)).all(axis=1)
    joints[~visible] = np.nan
    return joints


class MotionTracker:
    """Assign current boxes one-to-one using predicted position, IoU, and pose."""

    def __init__(self, max_missed=3, *, prioritize_direct=False):
        self.max_missed = max_missed
        self.prioritize_direct = prioritize_direct
        self.tracks = {}
        self.next_id = 1

    @staticmethod
    def _cost(track, box, joints, gap):
        predicted = track.bbox + np.tile(gap * track.velocity, 2)
        extent = box[2:] - box[:2]
        track_extent = track.bbox[2:] - track.bbox[:2]
        size_ratio = float(np.prod(extent) / np.prod(track_extent))
        if not .35 <= size_ratio <= 2.85:
            return np.inf
        scale = .5 * (np.linalg.norm(extent) + np.linalg.norm(track_extent))
        displacement = np.linalg.norm((box[:2] + box[2:] - predicted[:2] - predicted[2:]) / (2 * scale))
        overlap = box_iou(box, predicted)
        if displacement > .8 or (overlap < .05 and displacement > .45):
            return np.inf
        common = np.isfinite(joints[:, 0]) & np.isfinite(track.joints[:, 0])
        pose_cost = 0.
        if common.sum() >= 4:
            joint_errors = np.linalg.norm(joints[common] - track.joints[common], axis=1)
            pose_cost = .1 * min(np.median(joint_errors) / .35, 1.)
        return .52 * (1 - overlap) + .38 * displacement + .06 * (gap - 1) + pose_cost

    @staticmethod
    def _match(costs, active, sample):
        allowed = costs <= .8
        # Disallow ambiguous relinks to tracks that have been out of sight.
        for i, (_, track) in enumerate(active):
            if sample - track.last_seen > 1:
                for j in np.flatnonzero(allowed[i]):
                    other_boxes = np.delete(costs[i], j)
                    other_tracks = np.delete(costs[:, j], i)
                    alternative = min(other_boxes.min(initial=np.inf), other_tracks.min(initial=np.inf))
                    if alternative < costs[i, j] + .08:
                        allowed[i, j] = False
        # The large forbidden cost prefers valid assignments before minimizing their total cost.
        rows, cols = linear_sum_assignment(np.where(allowed, costs, 1e6))
        return [(i, j) for i, j in zip(rows, cols, strict=True) if allowed[i, j]]

    def update(self, detections, sample):
        self.tracks = {key: track for key, track in self.tracks.items()
                       if sample - track.last_seen <= self.max_missed + 1}
        active = list(self.tracks.items())
        boxes = [np.asarray(row["bbox"], dtype=float) for row in detections]
        shapes = [normalized_pose(row, box) for row, box in zip(detections, boxes, strict=True)]
        assigned = {}
        if active and boxes:
            costs = np.array([[self._cost(track, box, shape, sample - track.last_seen)
                               for box, shape in zip(boxes, shapes, strict=True)] for _, track in active])
            if self.prioritize_direct:
                direct, recovered = [], []
                for j, detection in enumerate(detections):
                    (recovered if detection.get("supported_by_other_view") else direct).append(j)
                first = self._match(costs[:, direct], active, sample)
                used = {i for i, _ in first}
                available = [i for i in range(len(active)) if i not in used]
                second = self._match(costs[np.ix_(available, recovered)], [active[i] for i in available], sample)
                assigned = {direct[j]: active[i][0] for i, j in first}
                assigned.update({recovered[j]: active[available[i]][0] for i, j in second})
            else:
                assigned = {j: active[i][0] for i, j in self._match(costs, active, sample)}

        for j, (row, box, shape) in enumerate(zip(detections, boxes, shapes, strict=True)):
            track_id = assigned.get(j)
            if track_id is None:
                track_id = self.next_id
                self.next_id += 1
                velocity = np.zeros(2)
                hits = 1
            else:
                track = self.tracks[track_id]
                measured = (box[:2] + box[2:] - track.bbox[:2] - track.bbox[2:]) / (2 * (sample - track.last_seen))
                velocity = .35 * track.velocity + .65 * measured
                hits = track.hits + 1
            self.tracks[track_id] = ImageTrack(box, velocity, shape, sample, hits)
            row["local_id"] = track_id
            row["hits"] = hits


@dataclass
class BEVTrack:
    pen: int
    xy: tuple[float, float]
    last_seen: int
    views: dict[str, tuple[int, dict]]


def coordinates(row):
    return row["x"], row["y"]


def observed_position(members):
    x, y = zip(*(coordinates(row) for row in members.values()), strict=True)
    return sum(x) / len(x), sum(y) / len(y)


def position_row(track_id, sample, members, xy, last_seen):
    return dict(
        track_id=track_id, x=xy[0], y=xy[1], sources=sorted(members),
        status="observed" if members else "last_seen",
        last_seen_sample=last_seen, missed_samples=sample - last_seen,
        detections={c: row["detection_index"] for c, row in members.items()},
        local_ids={c: row["local_id"] for c, row in members.items()},
        anchors={c: row["anchor"] for c, row in members.items()},
    )


def assign(costs):
    if not len(costs) or not len(costs[0]):
        return []
    costs = np.asarray(costs)
    allowed = np.isfinite(costs)
    rows, cols = linear_sum_assignment(np.where(allowed, costs, 1e6))
    return [(i, j) for i, j in zip(rows, cols, strict=True) if allowed[i, j]]


class GlobalBEVTracker:
    """Keep one persistent track per inferred animal across both cameras."""

    def __init__(self, gate=.10, divider=.5, single_hits=4, pair_hits=2, *, preserve_recent_distinct=False):
        self.gate = gate
        self.divider = divider
        self.single_hits = single_hits
        self.pair_hits = pair_hits
        self.recent_views = deque(maxlen=3) if preserve_recent_distinct else None
        self.lookback = max(single_hits, pair_hits) - 1
        self.tracks = {}
        self.owners = {"A": {}, "B": {}}
        self.assigned_ids = {"A": set(), "B": set()}
        self.unclaimed = {}
        self.single_streaks = {}
        self.aliases = {}
        self.alias_support = {}
        self.incompatible = set()
        self.next_id = 1

    def pen(self, row):
        return int(row["x"] >= self.divider)

    def _pair_distance(self, a, b):
        return dist(coordinates(a), coordinates(b)) if self.pen(a) == self.pen(b) else np.inf

    @staticmethod
    def _is_fragment(row, reference):
        confidence = reference.get("confidence", 0)
        if not row.get("supplemental") or confidence < .65 or confidence - row.get("confidence", 0) < .20:
            return False
        left, top, right, bottom = row["bbox"]
        ref_left, ref_top, ref_right, ref_bottom = reference["bbox"]
        area = (right - left) * (bottom - top)
        reference_area = (ref_right - ref_left) * (ref_bottom - ref_top)
        return area <= .5 * reference_area and box_iou(row["bbox"], reference["bbox"]) >= .15

    def _protected_relink(self, camera, row, history, sample):
        if self.recent_views is None or history is None:
            return False
        last_sample, last = history
        local_id, prior_id = row["local_id"], last["local_id"]
        confidence, prior_confidence = row.get("confidence", 0), last.get("confidence", 0)
        if sample - last_sample > 2 or local_id == prior_id or prior_confidence < .65:
            return False

        if self._is_fragment(row, last):
            return True
        if confidence < .65:
            return False

        distinct_samples = 0
        for step, views in self.recent_views:
            if step not in (last_sample - 1, last_sample):
                continue
            prior, candidate = views[camera].get(prior_id), views[camera].get(local_id)
            if prior is not None and candidate is not None and dist(coordinates(prior), coordinates(candidate)) >= .035:
                distinct_samples += 1
        return distinct_samples == 2

    def _relink_cost(self, track, camera, row, other, sample):
        if self.pen(row) != track.pen:
            return np.inf
        xy = coordinates(row)
        history = track.views.get(camera)
        last_sample, previous = (history[0], coordinates(history[1])) if history else (track.last_seen, track.xy)
        distance = dist(xy, previous)
        gap = sample - last_sample
        same_gate = self.gate * (1.1 if history is not None else .9)
        if gap <= 2:
            same_gate *= .8
        if history is not None and gap <= 8 and box_iou(row["bbox"], history[1]["bbox"]) >= .45:
            distance *= .6
        if other is None:
            if distance > same_gate:
                return np.inf
            # Prefer a recently observed track when reusing a local ID is impossible.
            return distance + min(sample - track.last_seen, 20) * .0005
        cross = self._pair_distance(row, other)
        if cross > 1.35 * self.gate or self._protected_relink(camera, row, history, sample):
            return np.inf
        return .65 * cross + .35 * min(distance, same_gate) if history is not None else cross

    @staticmethod
    def _birth_has_reliable_witnesses(front, back, fragments):
        return all(
            row["local_id"] not in fragments[camera]
            or witness.get("confidence", 0) >= .50 and witness.get("anchor") in ("feet", "trunk")
            for camera, row, witness in (("A", front, back), ("B", back, front))
        )

    def _pair_birth_cost(self, front_history, back_history, fragments):
        hits = max(1, self.pair_hits)
        if min(len(front_history), len(back_history)) < hits:
            return np.inf
        recent = zip(front_history[-hits:], back_history[-hits:], strict=True)
        if any(i != j or self._pair_distance(a, b) > self.gate or not self._birth_has_reliable_witnesses(a, b, fragments)
               for (i, a), (j, b) in recent):
            return np.inf
        return self._pair_distance(front_history[-1][1], back_history[-1][1])

    def _new_tracks(self, remaining, assignments, sample):
        current = {}
        for camera, rows in remaining.items():
            for row in rows:
                key = camera, row["local_id"]
                history = self.unclaimed.get(key, [])
                if history and (history[-1][0] != sample - 1 or self.pen(history[-1][1]) != self.pen(row)):
                    history = []
                current[key] = history[-self.lookback:] + [(sample, row)] if self.lookback else [(sample, row)]

        a, b = remaining["A"], remaining["B"]
        fragments = {"A": set(), "B": set()}
        if self.recent_views is not None:
            for camera, rows in remaining.items():
                references = [group[camera] for group in assignments.values() if camera in group]
                references.extend(track.views[camera][1] for track in self.tracks.values()
                                  if camera in track.views and sample - track.views[camera][0] <= 4)
                fragments[camera] = {row["local_id"] for row in rows
                                     if any(self._is_fragment(row, reference) for reference in references)}
        # An unconfirmed pair must leave both observations available for single-view births.
        paired = assign([[self._pair_birth_cost(current["A", x["local_id"]], current["B", y["local_id"]], fragments)
                          for y in b] for x in a])
        used_a, used_b = {i for i, _ in paired}, {j for _, j in paired}
        groups = ([{"A": a[i], "B": b[j]} for i, j in paired]
                  + [{"A": r} for i, r in enumerate(a) if i not in used_a]
                  + [{"B": r} for j, r in enumerate(b) if j not in used_b])
        backfill = {}
        single_streaks = {}
        for members in groups:
            histories = {c: current[c, r["local_id"]] for c, r in members.items()}
            if len(members) == 1:
                camera, row = next(iter(members.items()))
                key = camera, row["local_id"]
                if self.recent_views is not None:
                    if row["local_id"] in fragments[camera]:
                        continue
                    streak = min(len(histories[camera]), self.single_streaks.get(key, 0) + 1)
                    histories[camera] = histories[camera][-streak:]
                    single_streaks[key] = streak
                other = "B" if camera == "A" else "A"
                near_opposite = any(camera not in group and other in group
                                    and self._pair_distance(row, group[other]) <= 1.55 * self.gate
                                    for group in assignments.values())
                if near_opposite or len(histories[camera]) < self.single_hits:
                    continue

            first = next(iter(members.values()))
            track_id = self.next_id
            self.next_id += 1
            assignments[track_id] = members
            self.tracks[track_id] = BEVTrack(self.pen(first), coordinates(first), sample, {})

            # A birth can be displayed from its earliest supported observation.
            needs_witness = any(row["local_id"] in fragments[c] for c, row in members.items())
            earlier = {}
            for camera, history in histories.items():
                for step, row in history[:-1]:
                    earlier.setdefault(step, {})[camera] = row
                del current[camera, members[camera]["local_id"]]
            for step, group in sorted(earlier.items(), reverse=True):
                if needs_witness and (len(group) < 2 or not self._birth_has_reliable_witnesses(
                    group["A"], group["B"], fragments
                )):
                    break
                if len(group) == 2 and self._pair_distance(group["A"], group["B"]) > self.gate:
                    break
                xy = observed_position(group)
                backfill.setdefault(step, []).append(position_row(track_id, step, group, xy, step))
        self.unclaimed = current
        self.single_streaks = {key: streak for key, streak in single_streaks.items() if key in current}
        return backfill

    def _reconcile_aliases(self, assignments):
        visible = {c: [(track_id, members[c]) for track_id, members in assignments.items() if c in members]
                   for c in ("A", "B")}
        candidates = set()
        for a_id, first in visible["A"]:
            if set(self.tracks[a_id].views) != {"A"} or len(assignments[a_id]) != 1:
                continue
            for b_id, second in visible["B"]:
                if set(self.tracks[b_id].views) != {"B"} or len(assignments[b_id]) != 1:
                    continue
                distance = self._pair_distance(first, second)
                if distance > 1.25 * self.gate:
                    self.incompatible.add((a_id, b_id))
                else:
                    candidates.add((a_id, b_id))

        a, b = visible["A"], visible["B"]
        support = {}
        for i, j, _ in pairs([r for _, r in a], [r for _, r in b], .60 * self.gate, self.divider):
            key = a[i][0], b[j][0]
            if key not in candidates or key in self.incompatible:
                continue
            streak = self.alias_support.get(key, 0) + 1
            if streak < 4:
                support[key] = streak
                continue
            keep, drop = sorted(key)
            self.aliases[drop] = keep
            assignments[keep].update(assignments.pop(drop))
            dropped = self.tracks.pop(drop)
            for camera, (_, row) in dropped.views.items():
                old_id = row["local_id"]
                if self.owners[camera].get(old_id) == drop:
                    self.owners[camera][old_id] = keep
            self.tracks[keep].views.update(dropped.views)
        self.alias_support = support

    def update(self, views, sample):
        assignments = {track_id: {} for track_id in self.tracks}
        remaining = {c: [] for c in views}
        for camera, rows in views.items():
            for row in rows:
                track_id = self.owners[camera].get(row["local_id"])
                if track_id is not None and np.isfinite(
                    self._relink_cost(self.tracks[track_id], camera, row, None, sample)
                ):
                    assignments[track_id][camera] = row
                else:
                    remaining[camera].append(row)

        # A local tracker can drift. Limit disagreement before reusing a two-view link.
        for track_id, members in assignments.items():
            if len(members) < 2 or self._pair_distance(members["A"], members["B"]) <= 1.6 * self.gate:
                continue
            track = self.tracks[track_id]
            camera = max(members, key=lambda c: dist(coordinates(members[c]), coordinates(track.views[c][1])))
            remaining[camera].append(members.pop(camera))

        # Retry A once B can corroborate observations after its own relink.
        for camera in ("A", "B", "A"):
            rows = remaining[camera]
            other = "B" if camera == "A" else "A"
            free = [track_id for track_id, members in assignments.items() if camera not in members]
            costs = [[self._relink_cost(self.tracks[track_id], camera, row, assignments[track_id].get(other), sample)
                      for row in rows] for track_id in free]
            matched = assign(costs)
            for i, j in matched:
                assignments[free[i]][camera] = rows[j]
            used = {j for _, j in matched}
            remaining[camera] = [row for j, row in enumerate(rows) if j not in used]

        self._reconcile_aliases(assignments)
        # An observation with an established owner can be reassociated, but
        # temporary geometric disagreement must never create a second identity.
        novel = {c: [r for r in rows if r["local_id"] not in self.assigned_ids[c]] for c, rows in remaining.items()}
        backfill = self._new_tracks(novel, assignments, sample)
        points = []
        for track_id, members in assignments.items():
            track = self.tracks[track_id]
            members = {c: members[c] for c in ("A", "B") if c in members}
            if members:
                track.xy = observed_position(members)
                track.last_seen = sample
                for camera, row in members.items():
                    if camera in track.views:
                        old_id = track.views[camera][1]["local_id"]
                        if self.owners[camera].get(old_id) == track_id:
                            del self.owners[camera][old_id]
                    self.owners[camera][row["local_id"]] = track_id
                    self.assigned_ids[camera].add(row["local_id"])
                    track.views[camera] = sample, row
            points.append(position_row(track_id, sample, members, track.xy, track.last_seen))
        if self.recent_views is not None:
            self.recent_views.append((sample, {c: {r["local_id"]: r for r in rows} for c, rows in views.items()}))
        return points, backfill

    def finalize(self, frames):
        """Apply resolved aliases and stabilize display positions."""
        last = {}
        stabilizer = BEVStabilizer(self.divider)
        for sample, (views, points) in enumerate(frames):
            by_detection = {c: {r["detection_index"]: r for r in rows} for c, rows in views.items()}
            visible = {}
            for point in points:
                track_id = self.aliases.get(point["track_id"], point["track_id"])
                for camera, index in point["detections"].items():
                    visible.setdefault(track_id, {})[camera] = by_detection[camera][index]
            for track_id, members in visible.items():
                raw = observed_position(members)
                displayed = stabilizer.update(track_id, sample, members, raw)
                last[track_id] = raw, displayed, sample
            points[:] = [dict(position_row(i, sample, visible.get(i, {}), xy, step),
                              display_x=float(display_xy[0]), display_y=float(display_xy[1]))
                         for i, (xy, display_xy, step) in sorted(last.items())]
