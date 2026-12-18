"""Regression checks for pose filtering and persistent cross-camera tracks."""
import unittest

import numpy as np

from fuse_pose_bev import GlobalBEVTracker, MotionTracker
from pose_bev_filtering import add_supplemental_detections, filter_pose_detections, supported_weak_observations
from pose_bev_geometry import FloorProjection, position_at_floor
from pose_bev_stabilization import BEVStabilizer, STATIONARY_MAX_STEP


def box(x):
    return {"bbox": [x, 100, x + 54, 145], "points": None}


def point(x, key, index=0, y=.4):
    return dict(x=x, y=y, local_id=key, detection_index=index, anchor="trunk",
                bbox=[100 + 50 * index, 100, 148 + 50 * index, 150])


def pose_detection(bounds, score, joints=0):
    left, top, right, bottom = bounds
    points = np.zeros((17, 3))
    for joint, fraction in enumerate(np.linspace(.2, .8, joints)):
        points[joint] = (left + fraction * (right - left), (top + bottom) / 2, .9)
    return dict(bbox=bounds, score=score, points=points)


class DetectionFilterTest(unittest.TestCase):
    def test_discards_group_box_without_losing_separate_pigs(self):
        first = pose_detection([110, 105, 150, 140], .9, joints=6)
        second = pose_detection([162, 108, 204, 142], .8, joints=6)
        group = pose_detection([100, 100, 215, 150], .55)
        kept, _, rejected = filter_pose_detections([group, first, second], [])
        self.assertEqual([row["bbox"] for row in kept], [first["bbox"], second["bbox"]])
        self.assertEqual(rejected, {"group_box": 1})

    def test_low_score_needs_pose_support_and_inside_pen(self):
        polygon = np.array([(200, 0), (320, 0), (320, 200), (200, 200)], dtype=np.float32)
        good = pose_detection([100, 95, 150, 130], .35, joints=4)
        weak = pose_detection([25, 95, 75, 130], .35, joints=2)
        outside = pose_detection([225, 95, 275, 130], .9, joints=6)
        kept, _, rejected = filter_pose_detections([good, weak, outside], [polygon])
        self.assertEqual([row["bbox"] for row in kept], [good["bbox"]])
        self.assertEqual(rejected, {"outside_pen": 1, "weak_pose": 1})

    def test_overlap_requires_matching_joints(self):
        first = pose_detection([100, 100, 200, 150], .9, joints=6)
        duplicate = pose_detection([102, 101, 202, 151], .8, joints=6)
        neighbor = pose_detection([135, 100, 235, 150], .7, joints=6)
        kept, _, rejected = filter_pose_detections([first, duplicate, neighbor], [])
        self.assertEqual([row["bbox"] for row in kept], [first["bbox"], neighbor["bbox"]])
        self.assertEqual(rejected, {"duplicate_pose": 1})

    def test_supplemental_crop_admits_only_interior_distinct_boxes(self):
        primary = pose_detection([105, 105, 174, 170], .78, joints=6)
        clipped = pose_detection([200, 130, 240, 170], .75, joints=6)
        fragment = pose_detection([111, 120, 135, 147], .83, joints=4)
        neighbor = pose_detection([188, 115, 239, 156], .37, joints=1)
        merged = add_supplemental_detections([primary], [fragment, clipped, neighbor], [100, 100, 250, 170])
        kept, weak, rejected = filter_pose_detections(merged, [])
        self.assertEqual(kept, [primary])
        self.assertEqual([row["bbox"] for row in weak], [neighbor["bbox"]])
        self.assertEqual(rejected, {"weak_pose": 1})

    def test_weak_crop_requires_a_unique_reliable_counterpart(self):
        weak = [{"x": .19, "y": .98}]
        opposite = [{"x": .18, "y": .98, "confidence": .75, "anchor": "feet"}]
        self.assertEqual(supported_weak_observations([], weak, opposite, .5), [0])
        self.assertFalse(supported_weak_observations([{"x": .179, "y": .98}], weak, opposite, .5))
        weak_counterpart = [dict(opposite[0], anchor="box")]
        self.assertFalse(supported_weak_observations([], weak, weak_counterpart, .5))

    def test_opt_in_ignores_ineligible_opposite_witness_before_matching(self):
        weak = [dict(x=.20, y=.98)]
        reliable = dict(x=.23, y=.98, confidence=.75, anchor="trunk")
        ineligible = (dict(reliable, x=.20, anchor="box"), dict(reliable, x=.20, confidence=.40))
        for witness in ineligible:
            with self.subTest(witness=witness):
                opposite = [witness, reliable]
                self.assertEqual(supported_weak_observations([], weak, opposite, .5), [])
                self.assertEqual(
                    supported_weak_observations([], weak, opposite, .5, reliable_witnesses_only=True),
                    [0],
                )

    def test_high_resolution_pose_replaces_weak_box_without_adding_a_duplicate(self):
        weak = dict(pose_detection([120, 120, 180, 170], .52, joints=2), supplemental=True)
        strong = pose_detection([121, 122, 180, 169], .61, joints=6)
        merged = add_supplemental_detections([weak], [strong], [50, 50, 240, 240], source="overlapping_tile")
        kept, deferred, rejected = filter_pose_detections(merged, [])
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["bbox"], strong["bbox"])
        self.assertEqual(kept[0]["supplemental_source"], "overlapping_tile")
        self.assertEqual((deferred, rejected), ([], {}))


class FloorProjectionTest(unittest.TestCase):
    def setUp(self):
        self.projection = FloorProjection(np.diag([.001, .001, 1.]), np.array([.5, 1.2]), .10, (0., .55))

    def test_raised_body_moves_toward_camera_ground_point(self):
        actual = position_at_floor(np.array([.2, .5]), np.array([.5, 1.]), .1)
        np.testing.assert_allclose(actual, [.23, .55])

    def test_box_and_confident_torso_are_combined_before_height_correction(self):
        detection = pose_detection([100, 200, 300, 400], .78)
        detection["points"][3] = (160, 280, .9)
        detection["points"][4] = (280, 320, .88)
        actual = self.projection.project_detection(detection)
        expected_x = .5 / .55 * (.5 + .9 * (.214 - .5))
        self.assertEqual(actual["anchor"], "trunk")
        np.testing.assert_allclose([actual["x"], actual["y"]], [expected_x, .39])

    def test_divider_and_outside_floor_constraints(self):
        for y in (0., .5, 1.):
            np.testing.assert_allclose(self.projection.to_schematic((.55, y)), [.5, y])
        outside = pose_detection([1080, 300, 1170, 400], .78)
        self.assertIsNone(self.projection.project_detection(outside))


class BEVStabilizerTest(unittest.TestCase):
    def camera_view(self, x, pixel_shift=0, key=1):
        return dict(x=x, y=.4, local_id=key,
                    bbox=[200 + pixel_shift, 100, 320 + pixel_shift, 220])

    def test_alternating_camera_sources_preserve_stationary_position(self):
        stabilizer = BEVStabilizer()
        a, b = self.camera_view(.2), self.camera_view(.26)
        anchor = stabilizer.update(1, 0, {"A": a, "B": b}, (.23, .4))
        for sample, members, raw in (
            (1, {"A": a}, (.2, .4)), (2, {"B": b}, (.26, .4)), (3, {"A": a, "B": b}, (.23, .4)),
            (4, {"B": b}, (.26, .4)), (5, {"A": a}, (.2, .4)),
        ):
            np.testing.assert_allclose(stabilizer.update(1, sample, members, raw), anchor)

    def test_pose_spike_with_stationary_box_has_limited_effect(self):
        stabilizer = BEVStabilizer()
        start = stabilizer.update(1, 0, {"A": self.camera_view(.2)}, (.2, .4))
        spike = stabilizer.update(1, 1, {"A": self.camera_view(.3)}, (.3, .4))
        self.assertLessEqual(abs(spike[0] - start[0]), STATIONARY_MAX_STEP + 1e-12)

    def test_sustained_slow_motion_from_one_camera_is_followed(self):
        stabilizer = BEVStabilizer()
        for sample in range(9):
            x = .2 + .008 * sample
            xy = stabilizer.update(1, sample, {"A": self.camera_view(x, pixel_shift=6 * sample)}, (x, .4))
        self.assertLess(x - xy[0], .012)

    def test_two_cameras_that_move_together_get_a_faster_update(self):
        stabilizer = BEVStabilizer()
        for sample in range(2):
            a, b = self.camera_view(.2 + sample * .04, pixel_shift=24 * sample), self.camera_view(
                .26 + sample * .04, pixel_shift=24 * sample
            )
            raw = (a["x"] + b["x"]) * .5
            xy = stabilizer.update(1, sample, {"A": a, "B": b}, (raw, .4))
        self.assertLess(raw - xy[0], .01)

    def test_camera_offset_cannot_move_a_track_across_the_divider(self):
        stabilizer = BEVStabilizer()
        stabilizer.update(1, 0, {"A": self.camera_view(.42), "B": self.camera_view(.49)}, (.455, .4))
        for sample in range(1, 22):
            xy = stabilizer.update(1, sample, {"A": self.camera_view(.499)}, (.499, .4))
            self.assertLess(xy[0], .5)


class MotionTrackerTest(unittest.TestCase):
    def test_direct_detection_keeps_its_best_link_when_priority_is_enabled(self):
        for prioritize_direct, expected in ((False, (2, 1)), (True, (1, 3))):
            with self.subTest(prioritize_direct=prioritize_direct):
                tracker = MotionTracker(prioritize_direct=True) if prioritize_direct else MotionTracker()
                tracker.update([box(0), box(40)], 0)
                direct = box(12)
                recovered = dict(box(-35), supported_by_other_view=True)
                tracker.update([recovered, direct], 1)
                self.assertEqual((direct["local_id"], recovered["local_id"]), expected)

    def test_motion_keeps_ids_as_tracks_pass(self):
        tracker = MotionTracker()
        for step, (a, b) in enumerate([(0, 140), (20, 120), (40, 100), (63, 77), (87, 53)]):
            first, second = box(a), box(b)
            detections = [second, first] if step % 2 else [first, second]
            tracker.update(detections, step)
            self.assertEqual((first["local_id"], second["local_id"]), (1, 2))
            self.assertEqual((first["hits"], second["hits"]), (step + 1, step + 1))

    def test_short_gap_reuses_id_and_long_gap_expires(self):
        tracker = MotionTracker(max_missed=3)
        tracker.update([box(10)], 0)
        tracker.update([box(25)], 1)
        for sample in (2, 3, 4):
            tracker.update([], sample)
        near = box(85)
        tracker.update([near], 5)
        self.assertEqual(near["local_id"], 1)
        for sample in (6, 7, 8, 9):
            tracker.update([], sample)
        near = box(85)
        tracker.update([near], 10)
        self.assertEqual(near["local_id"], 2)


def track_frames(tracker, camera_rows):
    frames = []
    for sample, (a, b) in enumerate(camera_rows):
        views = {"A": a, "B": b}
        points, backfill = tracker.update(views, sample)
        for step, earlier in backfill.items():
            frames[step][1].extend(earlier)
        frames.append((views, points))
    tracker.finalize(frames)
    return [points for _, points in frames]


class GlobalBEVTrackerTest(unittest.TestCase):
    def test_fragment_deferral_keeps_history_for_a_confirmed_pair(self):
        reference = dict(point(.12, 1), confidence=.85, bbox=[100, 100, 200, 200])
        fragment = dict(point(.36, 2, index=1), confidence=.4, supplemental=True, bbox=[140, 100, 185, 160])
        weak_opposite = dict(point(.36, 9), confidence=.32, anchor="trunk")
        opposite = dict(weak_opposite, confidence=.72)
        tracker = GlobalBEVTracker(single_hits=4, preserve_recent_distinct=True)
        rows = [([reference], [])] * 4 + [([reference, fragment], [])] * 4
        rows += [([reference, fragment], [weak_opposite])] * 2
        rows += [([reference, fragment], [opposite])] * 2
        frames = track_frames(tracker, rows)
        self.assertEqual([len(points) for points in frames], [1] * 10 + [2] * 2)
        self.assertEqual(frames[-1][1]["local_ids"], {"A": 2, "B": 9})

    def test_fragment_can_form_single_view_track_after_recent_reference_expires(self):
        reference = dict(point(.12, 1), confidence=.85, bbox=[100, 100, 200, 200])
        fragment = dict(point(.36, 2, index=1), confidence=.4, supplemental=True, bbox=[140, 100, 185, 160])
        unrelated = dict(fragment, x=.49, local_id=3, detection_index=2, bbox=[280, 100, 325, 160])
        tracker = GlobalBEVTracker(single_hits=2, preserve_recent_distinct=True)
        frames = track_frames(tracker, [([reference], [])] * 2 + [([fragment, unrelated], [])] * 6)
        self.assertEqual([len(points) for points in frames], [1, 1, 2, 2, 2, 2, 3, 3])
        self.assertEqual(frames[2][1]["local_ids"], {"A": 3})
        self.assertEqual(frames[6][2]["local_ids"], {"A": 2})

    def test_cross_view_relink_leaves_room_for_original_after_two_partial_boxes(self):
        original = dict(point(.20, 1), confidence=.8, bbox=[100, 100, 200, 200])
        partial = dict(point(.24, 2), confidence=.4, supplemental=True, bbox=[140, 100, 185, 160])
        opposite = point(.22, 9)
        rows = [([original], [opposite])] * 2 + [([partial], [opposite])] * 2 + [([original], [opposite])]
        default = track_frames(GlobalBEVTracker(), rows)
        guarded = track_frames(GlobalBEVTracker(preserve_recent_distinct=True), rows)
        self.assertEqual(default[2][0]["local_ids"], {"A": 2, "B": 9})
        self.assertEqual([points[0]["local_ids"] for points in guarded[2:4]], [{"B": 9}] * 2)
        self.assertEqual(guarded[4][0]["local_ids"], {"A": 1, "B": 9})
        self.assertEqual(guarded[4][0]["track_id"], guarded[1][0]["track_id"])

    def test_cross_view_relink_preserves_recent_distinct_camera_ids(self):
        original = dict(point(.20, 1), confidence=.8)
        neighbor = dict(point(.26, 2, index=1), confidence=.8)
        opposite = point(.22, 9)
        rows = [([original, neighbor], [opposite])] * 2 + [([neighbor], [opposite])]
        default = track_frames(GlobalBEVTracker(), rows)
        guarded = track_frames(GlobalBEVTracker(preserve_recent_distinct=True), rows)
        self.assertEqual(default[-1][0]["local_ids"], {"A": 2, "B": 9})
        self.assertEqual(guarded[-1][0]["local_ids"], {"B": 9})

    def test_cross_view_relink_accepts_new_local_id_without_distinct_history(self):
        original = dict(point(.20, 1), confidence=.8)
        replacement = dict(point(.24, 2), confidence=.8)
        opposite = point(.22, 9)
        rows = [([original], [opposite])] * 2 + [([replacement], [opposite])]
        frames = track_frames(GlobalBEVTracker(preserve_recent_distinct=True), rows)
        self.assertEqual(frames[-1][0]["local_ids"], {"A": 2, "B": 9})
        self.assertEqual(frames[-1][0]["track_id"], frames[0][0]["track_id"])

    def test_midpoint_single_camera_last_seen_and_recapture_share_the_id(self):
        both = ([point(.20, 3, y=.40)], [point(.26, 19, y=.44)])
        single = ([point(.23, 3, y=.42)], [])
        empty = ([], [])
        returning = ([], [point(.28, 39, y=.46)])
        rows = [both, both, single] + [empty] * 20 + [returning]
        frames = track_frames(GlobalBEVTracker(), rows)
        self.assertTrue(all(len(points) == 1 for points in frames))
        points = [frame[0] for frame in frames]
        self.assertEqual(len({p["track_id"] for p in points}), 1)
        self.assertEqual(points[0]["sources"], ["A", "B"])
        self.assertAlmostEqual(points[0]["x"], .23)
        self.assertAlmostEqual(points[0]["y"], .42)
        self.assertEqual((points[2]["sources"], points[2]["x"], points[2]["y"]), (["A"], .23, .42))
        for age, p in enumerate(points[3:-1], start=1):
            self.assertEqual((p["status"], p["x"], p["y"]), ("last_seen", .23, .42))
            self.assertEqual((p["missed_samples"], p["detections"]), (age, {}))
            self.assertEqual((p["display_x"], p["display_y"]), (points[2]["display_x"], points[2]["display_y"]))
        self.assertEqual((points[-1]["sources"], points[-1]["x"], points[-1]["y"]), (["B"], .28, .46))

    def test_single_camera_tracks_remain_separate_when_close(self):
        a = [point(.20, 1), point(.22, 2, index=1)]
        b = [point(.21, 4), point(.23, 5, index=1)]
        frames = track_frames(GlobalBEVTracker(), [(a, [])] * 4 + [(a, b)] * 5)
        self.assertTrue(all(len(points) == 2 for points in frames))
        self.assertTrue(all(p["sources"] == ["A"] for p in frames[0]))
        self.assertTrue(all(p["sources"] == ["A", "B"] for p in frames[-1]))
        self.assertEqual({p["detections"]["B"] for p in frames[-1]}, {0, 1})

    def test_unstable_opposite_ids_do_not_prevent_single_camera_birth(self):
        rows = [
            ([point(.20, 1)], [point(.21, local_id)])
            for local_id in range(10, 20)
        ]
        frames = track_frames(GlobalBEVTracker(), rows)
        self.assertEqual([len(points) for points in frames], [1] * len(rows))
        self.assertEqual(len({points[0]["track_id"] for points in frames}), 1)
        self.assertEqual(frames[0][0]["sources"], ["A"])
        self.assertTrue(all("A" in points[0]["sources"] for points in frames))

    def test_divider_keeps_separate_tracks(self):
        rows = ([point(.495, 1)], [point(.505, 1)])
        frames = track_frames(GlobalBEVTracker(), [rows] * 5)
        self.assertTrue(all(len(points) == 2 for points in frames))
        self.assertEqual([p["sources"] for p in frames[-1]], [["A"], ["B"]])

    def test_birth_history_restarts_when_local_observations_cross_divider(self):
        left = ([point(.49, 1)], [])
        right = ([point(.51, 1)], [])
        frames = track_frames(GlobalBEVTracker(), [left] * 3 + [right] * 4)
        self.assertEqual(frames[:3], [[], [], []])
        self.assertEqual([len(points) for points in frames[3:]], [1] * 4)
        self.assertTrue(all(points[0]["x"] == .51 for points in frames[3:]))
        self.assertEqual(len({points[0]["track_id"] for points in frames[3:]}), 1)

    def test_abrupt_same_pen_owner_jump_preserves_last_seen_position(self):
        initial = ([point(.05, 1)], [])
        jump = ([point(.45, 1)], [])
        returning = ([point(.07, 1)], [])
        frames = track_frames(GlobalBEVTracker(), [initial] * 4 + [jump, returning])
        self.assertEqual([len(points) for points in frames], [1] * 6)
        previous, missed, resumed = [points[0] for points in frames[-3:]]
        self.assertEqual(missed["status"], "last_seen")
        self.assertEqual((missed["x"], missed["y"]), (previous["x"], previous["y"]))
        self.assertEqual(missed["missed_samples"], 1)
        self.assertEqual(resumed["status"], "observed")
        self.assertEqual(resumed["x"], .07)
        self.assertEqual(resumed["track_id"], previous["track_id"])

    def test_new_opposite_id_can_corroborate_owner_after_a_jump(self):
        initial = ([point(.10, 1)], [point(.12, 2)])
        returning = ([point(.28, 1)], [point(.20, 3)])
        rows = [initial] * 3 + [returning]
        for camera_rows in (rows, [(b, a) for a, b in rows]):
            frames = track_frames(GlobalBEVTracker(), camera_rows)
            self.assertEqual(len(frames[-1]), 1)
            self.assertEqual(frames[-1][0]["sources"], ["A", "B"])
            self.assertEqual(frames[-1][0]["track_id"], frames[0][0]["track_id"])
            self.assertAlmostEqual(frames[-1][0]["x"], .24)

    def test_geometric_conflict_cannot_rebirth_an_owned_detection(self):
        close = ([point(.20, 1)], [point(.24, 9)])
        conflict = ([point(.20, 1)], [point(.42, 9)])
        frames = track_frames(GlobalBEVTracker(), [close] * 3 + [conflict] * 10 + [close])
        self.assertTrue(all(len(points) == 1 for points in frames))
        self.assertEqual(frames[-2][0]["sources"], ["A"])
        self.assertEqual(frames[-1][0]["sources"], ["A", "B"])

    def test_replaced_local_id_cannot_create_a_second_global_track(self):
        initial = ([point(.20, 1)], [])
        returning = ([point(.21, 2)], [])
        repeated = ([point(.21, 2), point(.22, 1, index=1)], [])
        frames = track_frames(GlobalBEVTracker(), [initial] * 4 + [([], []), returning] + [repeated] * 5)
        self.assertTrue(all(len(points) == 1 for points in frames))
        self.assertEqual(frames[4][0]["status"], "last_seen")
        self.assertEqual(frames[-1][0]["local_ids"], {"A": 2})
        self.assertEqual(frames[0][0]["track_id"], frames[-1][0]["track_id"])

    def test_persistent_match_resolves_old_single_camera_aliases(self):
        only_a = ([point(.20, 1)], [])
        only_b = ([], [point(.31, 2)])
        close = ([point(.20, 1)], [point(.24, 2)])
        tracker = GlobalBEVTracker()
        frames = track_frames(tracker, [only_a] * 4 + [only_b] * 4 + [close] * 4)
        self.assertEqual(tracker.aliases, {2: 1})
        self.assertTrue(all(len(points) == 1 for points in frames))
        self.assertEqual(frames[0][0]["sources"], ["A"])
        self.assertEqual(frames[4][0]["sources"], ["B"])
        self.assertEqual(frames[8][0]["sources"], ["A", "B"])
        self.assertAlmostEqual(frames[8][0]["x"], .22)

    def test_distinct_history_blocks_alias_merge_when_pigs_approach(self):
        separated = ([point(.20, 1)], [point(.38, 2)])
        close = ([point(.20, 1)], [point(.24, 2)])
        tracker = GlobalBEVTracker()
        frames = track_frames(tracker, [separated] * 5 + [close] * 8)
        self.assertFalse(tracker.aliases)
        self.assertTrue(all(len(points) == 2 for points in frames))

    def test_one_frame_noise_never_becomes_a_persistent_track(self):
        tracker = GlobalBEVTracker()
        frames = track_frames(tracker, [([point(.2, 1)], []), ([], []), ([], []), ([], [])])
        self.assertEqual(frames, [[], [], [], []])


if __name__ == "__main__":
    unittest.main()
