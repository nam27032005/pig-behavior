"""Use YOLOv8n-pose boxes and keypoints for two-camera BEV fusion."""
import argparse
import csv
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO

from build_relative_barn_map import RECT, render as render_barn_map
from pig_pose_yolov8 import MODEL_DIR, ROIS, annotate_pose, merge_pose, predict_pose
from pose_bev_common import ROOT, SequentialFrames, project, read_json, sha256
from render_fonts import sans_font
from pose_bev_filtering import add_supplemental_detections, filter_pose_detections, supported_weak_observations
from pose_bev_geometry import FloorProjection, camera_ground_point
from pose_bev_stabilization import DEADBAND, STATIONARY_MAX_STEP
from pose_bev_tracking import GlobalBEVTracker, MotionTracker

REGIONS = ROOT / "calibration/pose_bev_regions.json"
FLOOR_CONFIG = ROOT / "calibration/pose_bev_floor.json"
CAMERAS = {"A": "front", "B": "back"}
STEP, MAX_LOCAL_MISSED = .5, 3
LARGE_IMGSZ = 960
COLORS = {("A",): "#266ab0", ("B",): "#bd551e", ("A", "B"): "#1f7e50", (): "#6a737d"}
KEYPOINT_NAMES = (
    "L_Eye", "R_Eye", "Nose", "Neck", "Tail_Root", "L_Shoulder", "L_Elbow",
    "L_F_Paw", "R_Shoulder", "R_Elbow", "R_F_Paw", "L_Hip", "L_Knee", "L_B_Paw",
    "R_Hip", "R_Knee", "R_B_Paw",
)


def load_floor_projections(config):
    matrices = {c: np.asarray(config["image_to_floor"][name], dtype=float)
                for c, name in CAMERAS.items()}
    if any(h.shape != (3, 3) or not np.isfinite(h).all() or np.linalg.matrix_rank(h) != 3 for h in matrices.values()):
        raise ValueError("Invalid projection")

    divider_points = project(matrices["A"], config["divider_front_image_pixels"])
    if not np.isfinite(divider_points).all() or np.ptp(divider_points[:, 1]) < .1:
        raise ValueError("Invalid floor divider samples")
    divider = tuple(np.polyfit(divider_points[:, 1], divider_points[:, 0], 1))
    lo, hi = np.polyval(divider, [0, 1])
    if not (.3 < lo < .7 and .3 < hi < .7):
        raise ValueError("Divider lies outside the middle of the floor")
    projections = {}
    for c, name in CAMERAS.items():
        intrinsics = np.asarray(read_json(ROOT / f"calibration/{name}_calibration.json")["newK"])
        height = config["body_height_fractions"][name]
        if not 0 <= height < .3:
            raise ValueError("Invalid relative body height")
        projections[c] = FloorProjection(matrices[c], camera_ground_point(matrices[c], intrinsics), height, divider)
    return projections


def project_observations(detections, projection):
    observations = []
    for index, detection in enumerate(detections):
        observation = projection.project_detection(detection)
        if observation is None:
            continue
        observation.update(bbox=detection["bbox"], detection_index=index, local_id=detection["local_id"],
                           hits=detection["hits"], supplemental=detection.get("supplemental", False),
                           supplemental_source=detection.get("supplemental_source"),
                           supported_by_other_view=detection.get("supported_by_other_view", False))
        observations.append(observation)
    return observations


def recover_supplemental_pose(
    detections, weak_candidates, rejected, projections, divider, *, reliable_witnesses_only=False
):
    accepted = {c: [obs for row in rows if (obs := projections[c].project_detection(row)) is not None]
                for c, rows in detections.items()}
    for c, rows in weak_candidates.items():
        other = "B" if c == "A" else "A"
        projected = [(row, obs) for row in rows if (obs := projections[c].project_detection(row)) is not None]
        supported = supported_weak_observations(
            accepted[c], [obs for _, obs in projected], accepted[other], divider,
            reliable_witnesses_only=reliable_witnesses_only,
        )
        for index in supported:
            detections[c].append(dict(projected[index][0], supported_by_other_view=True))
        if supported:
            remaining = rejected[c]["weak_pose"] - len(supported)
            if remaining:
                rejected[c]["weak_pose"] = remaining
            else:
                del rejected[c]["weak_pose"]


def scan_pose(model, image, camera, regions):
    crop = regions["supplemental_crops"][camera]
    width, height = regions["input_size"]
    scan = regions["overlapping_scan"]
    primary = (predict_pose(model, image), predict_pose(model, image, ROIS[camera]))
    specs = [(crop["bounds"], crop["imgsz"], "crop", np.inf),
             ((0, 0, width, height), LARGE_IMGSZ, "large_frame", .18 * width * height)]
    specs.extend((tile, scan["imgsz"], "overlapping_tile", .18 * width * height) for tile in scan["tiles"])
    supplemental = [
        (predict_pose(model, image, None if source == "large_frame" else bounds, imgsz=imgsz),
         bounds, source, max_area)
        for bounds, imgsz, source, max_area in specs
    ]
    return primary, supplemental


def merge_pose_passes(primary, supplemental):
    rows = merge_pose(*primary)
    for candidates, bounds, source, max_area in supplemental:
        rows = add_supplemental_detections(rows, candidates, bounds, source=source, max_area=max_area)
    return rows


def map_panel(layout, solution, fonts):
    font, bold, small = fonts
    panel = Image.new("RGB", (1280, 492), "#f5f7f3")
    panel.paste(layout, (26, 52))
    draw = ImageDraw.Draw(panel)
    draw.text((26, 15), "BẢN ĐỒ THEO DÕI CÁ THỂ", font=bold, fill="#203a30")
    draw.text((27, 465), "Camera trước nhìn lên sơ đồ · Tọa độ tương đối 0–1", font=font, fill="#3c544b")
    points = solution["points"]
    for point in sorted(points, key=lambda p: len(p["sources"])):
        color = COLORS[tuple(point["sources"])]
        x = 26 + round((layout.width - 1) * point.get("display_x", point["x"]))
        y = 52 + round((layout.height - 1) * point.get("display_y", point["y"]))
        draw.ellipse((x-7, y-7, x+7, y+7), fill=color, outline="white", width=2)
        draw.text((x, y - 9), str(point["track_id"]), font=small, anchor="ms",
                  fill=color, stroke_width=2, stroke_fill="white")
    labels = {("A", "B"): "Hai camera · Trung điểm", ("A",): "Chỉ camera trước",
              ("B",): "Chỉ camera sau", (): "Giữ vị trí cuối"}
    counts = Counter(tuple(point["sources"]) for point in points)
    for index, (sources, label) in enumerate(labels.items()):
        top = 102 + 49 * index
        draw.ellipse((846, top, 864, top + 18), fill=COLORS[sources])
        draw.text((879, top-2), f"{label}   {counts[sources]}", font=font, fill="#203a30")
    draw.text((846, 328), f"Track đang giữ   {len(points)}", font=bold, fill="#203a30")
    return panel


def render_frame(images, detections, edges, solution, layout, fonts, times, model_name="YOLOv8n-pose"):
    font, bold, small = fonts
    canvas = Image.new("RGB", (1920, 1080), "#d8e2da")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 1920, 50), fill="#173b30")
    draw.text((24, 10), "GHÉP HAI CAMERA TRÊN BEV TƯƠNG ĐỐI", font=bold, fill="white")
    draw.text((1045, 16), f"{model_name} · Vị trí BEV đã ổn định", font=font, fill="#dcebe3")
    for column, camera in enumerate(CAMERAS):
        x = 960 * column
        image = annotate_pose(images[camera], detections[camera], edges)
        preview = cv2.resize(image, (928, 522), interpolation=cv2.INTER_AREA)
        canvas.paste(Image.fromarray(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)), (x+16, 56))
        by_detection = {row["detection_index"]: row for row in solution["views"][camera]}
        for point in solution["points"]:
            index = point["detections"].get(camera)
            if index is not None:
                left, top, _, _ = detections[camera][index]["bbox"]
                label = str(point["track_id"])
                draw.text((x + 16 + left * 928 / 1920, 56 + top * 522 / 1080), label,
                          font=small, fill="white", stroke_width=2, stroke_fill="#172c27")
                ax, ay = by_detection[index]["image_point"]
                if 0 <= ax < 1920 and 0 <= ay < 1080:
                    ax, ay = x + 16 + ax * 928 / 1920, 56 + ay * 522 / 1080
                    draw.ellipse((ax-4, ay-4, ax+4, ay+4), fill=COLORS[tuple(point["sources"])], outline="white", width=1)
        name = "CAMERA TRƯỚC" if camera == "A" else "CAMERA SAU"
        draw.rounded_rectangle((x+24, 66, x+348, 99), radius=5, fill="#172c27")
        time = f"{times[camera]:.1f}".replace(".", ",")
        draw.text((x+35, 70), f"{name}   {time} s", font=font, fill="white")
    draw.rectangle((0, 588, 1920, 1080), fill="#f5f7f3")
    canvas.paste(map_panel(layout, solution, fonts), (320, 588))
    return np.asarray(canvas)


def write_csv(path, rows, *, fieldnames=None):
    if fieldnames is None:
        if not rows:
            return
        fieldnames = list(rows[0])
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def export_video(output, paths, frames, edges, layout, fonts, started, *, model_name="YOLOv8n-pose"):
    frame_rows = []
    with ExitStack() as stack:
        readers = {camera: SequentialFrames(path) for camera, path in paths.items()}
        for reader in readers.values():
            stack.callback(reader.close)
        encoder = imageio_ffmpeg.write_frames(
            str(output / "fusion_pose_bev.mp4"), (1920, 1080), pix_fmt_in="rgb24", fps=1/STEP,
            codec="libx264", quality=None, macro_block_size=1,
            output_params=["-preset", "veryfast", "-crf", "21", "-movflags", "+faststart", "-threads", "2"],
        )
        encoder.send(None)
        stack.callback(encoder.close)
        samples = stack.enter_context((output / "vi_tri_bev.jsonl").open("x", encoding="utf-8"))
        for index, (seconds, raw_counts, detections, rejected, pose) in enumerate(frames):
            samples.write(json.dumps(dict(sample=index, seconds=seconds, rejected=rejected, methods={"pose": pose}),
                                     allow_nan=False) + "\n")
            views, points = pose["views"], pose["points"]
            counts = Counter(len(p["sources"]) for p in points)
            used = sum(count * sources for sources, count in counts.items())
            frame_rows.append(dict(
                sample=index, front_seconds=seconds["A"], back_seconds=seconds["B"], method="pose",
                raw_front_detections=raw_counts["A"], raw_back_detections=raw_counts["B"],
                front_detections=len(detections["A"]), back_detections=len(detections["B"]),
                front_on_map=len(views["A"]), back_on_map=len(views["B"]),
                paired=counts[2], single_view=counts[1], last_seen=counts[0], displayed_points=len(points),
                unassigned_observations=len(views["A"]) + len(views["B"]) - used,
            ))
            images = {camera: reader.read(seconds[camera]) for camera, reader in readers.items()}
            frame = render_frame(images, detections, edges, pose, layout, fonts, seconds, model_name=model_name)
            encoder.send(frame)
            front_time = seconds["A"]
            if front_time in (0, 13, 30, 60, 88, 112):
                Image.fromarray(frame).save(output / f"bev_{front_time:05.1f}s.jpg", quality=94)
            if index % 64 == 0 or index == len(frames) - 1:
                print(f"Xuất {index+1}/{len(frames)} cặp khung | {perf_counter()-started:.1f}s", flush=True)
    return frame_rows


def main(output, max_samples):
    sync = read_json(ROOT / "calibration/camera_sync.json")
    paths = {camera: ROOT / sync["videos"][name] for camera, name in CAMERAS.items()}
    hashes = {name: sha256(paths[camera]) for camera, name in CAMERAS.items()}
    calibration = read_json(FLOOR_CONFIG)
    if hashes != calibration["video_sha256"]:
        raise ValueError("The calibration must refer to these undistorted videos")
    projections = load_floor_projections(calibration)
    regions = read_json(REGIONS)
    if regions["video_paths"] != sync["videos"]:
        raise ValueError("The ignore regions must refer to these undistorted videos")
    polygons = {camera: [np.asarray(polygon, dtype=np.float32) for polygon in regions["ignored_polygons"][name]]
                for camera, name in CAMERAS.items()}
    for camera_polygons in polygons.values():
        for polygon in camera_polygons:
            if (polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3
                    or not np.isfinite(polygon).all() or cv2.contourArea(polygon) <= 0):
                raise ValueError("Invalid ignore region")
    crops = {camera: regions["supplemental_crops"][name] for camera, name in CAMERAS.items()}
    width, height = regions["input_size"]
    scan = regions["overlapping_scan"]
    for bounds in [crop["bounds"] for crop in crops.values()] + scan["tiles"]:
        left, top, right, bottom = bounds
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("Invalid pose crop")
    if min(scan["imgsz"], *(crop["imgsz"] for crop in crops.values())) <= 0:
        raise ValueError("Invalid pose inference size")
    checkpoint = MODEL_DIR / "best.pt"
    metadata = read_json(MODEL_DIR / "keypoints.json")
    if tuple(metadata["landmarks"]) != KEYPOINT_NAMES:
        raise ValueError("Unexpected keypoint schema in pose metadata")
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    model = YOLO(str(checkpoint))
    if model.names != {0: "pig"} or model.model.yaml["kpt_shape"] != [17, 3]:
        raise ValueError("Expected fine-tuned pig pose weights")
    output.mkdir(parents=True, exist_ok=False)
    layout = render_barn_map().crop(RECT).resize((760, 400), Image.Resampling.LANCZOS)
    fonts = (sans_font(20), sans_font(27, bold=True), sans_font(15, bold=True))
    frames = []
    tracker = GlobalBEVTracker()
    local_tracks = {camera: MotionTracker(max_missed=MAX_LOCAL_MISSED) for camera in CAMERAS}
    rejected_totals = {camera: Counter() for camera in CAMERAS}
    supported_totals = Counter()
    multiscale_totals = Counter()
    offset = float(sync["back_offset_seconds"])
    started = perf_counter()
    with ExitStack() as stack:
        readers = {camera: SequentialFrames(path) for camera, path in paths.items()}
        for reader in readers.values():
            stack.callback(reader.close)
            shape = (reader.cap.get(cv2.CAP_PROP_FRAME_WIDTH), reader.cap.get(cv2.CAP_PROP_FRAME_HEIGHT), reader.fps)
            if shape != (*regions["input_size"], sync["fps"]):
                raise ValueError("Unexpected video size or frame rate for the supplied calibration")
        duration = min(reader.cap.get(cv2.CAP_PROP_FRAME_COUNT) / reader.fps - (offset if camera == "B" else 0)
                       for camera, reader in readers.items())
        times = np.arange(0, duration, STEP)
        if max_samples:
            times = times[:max_samples]
        if not len(times):
            raise ValueError("The aligned videos have no common samples")
        for index, front_time in enumerate(times):
            seconds = {"A": float(front_time), "B": float(front_time + offset)}
            images = {camera: reader.read(seconds[camera]) for camera, reader in readers.items()}
            raw_detections, detections, weak, rejected = {}, {}, {}, {}
            for camera, image in images.items():
                rows = merge_pose_passes(*scan_pose(model, image, CAMERAS[camera], regions))
                raw_detections[camera] = rows
                detections[camera], weak[camera], rejected[camera] = filter_pose_detections(rows, polygons[camera])
            recover_supplemental_pose(detections, weak, rejected, projections, tracker.divider)
            for camera, rows in detections.items():
                rejected_totals[camera].update(rejected[camera])
                supported_totals[camera] += sum(row.get("supported_by_other_view", False) for row in rows)
                multiscale_totals[camera] += sum(
                    row.get("supplemental_source") in ("large_frame", "overlapping_tile") for row in rows
                )
                local_tracks[camera].update(rows, index)
            views = {camera: project_observations(rows, projections[camera]) for camera, rows in detections.items()}
            points, backfill = tracker.update(views, index)
            for sample, earlier in backfill.items():
                frames[sample][-1]["points"].extend(earlier)
            outside = {c: len(detections[c]) - len(views[c]) for c in CAMERAS}
            pose = dict(views=views, points=points, outside=outside)
            frames.append((seconds, {c: len(rows) for c, rows in raw_detections.items()},
                           detections, rejected, pose))
            if index % 32 == 0 or index == len(times) - 1:
                print(f"Theo dõi {index+1}/{len(times)} cặp khung | {perf_counter()-started:.1f}s", flush=True)

    tracker.finalize((pose["views"], pose["points"]) for _, _, _, _, pose in frames)
    frame_rows = export_video(output, paths, frames, metadata["kinematic_edges"], layout, fonts, started)
    write_csv(output / "theo_khung.csv", frame_rows)
    diagnostic = {
        "totals": {key: sum(row[key] for row in frame_rows)
                   for key in ("paired", "single_view", "last_seen", "unassigned_observations")},
        "tracks": len(tracker.tracks),
        "median_displayed_points": float(np.median([row["displayed_points"] for row in frame_rows])),
        "max_displayed_points": max(row["displayed_points"] for row in frame_rows),
    }
    report = dict(
        checkpoint=str(checkpoint.relative_to(ROOT)), checkpoint_sha256=sha256(checkpoint),
        model="YOLOv8n-pose",
        roi=ROIS, supplemental_crops=regions["supplemental_crops"], large_frame_imgsz=LARGE_IMGSZ,
        overlapping_scan=scan,
        video_sha256=hashes, common_seconds=duration, front_seconds=[float(times[0]), float(times[-1])],
        sampled_pairs=len(times), step_seconds=STEP, back_offset_seconds=offset,
        calibration=str(FLOOR_CONFIG.relative_to(ROOT)),
        projection_matrices={c: p.matrix.tolist() for c, p in projections.items()},
        camera_ground_points={c: p.ground_point.tolist() for c, p in projections.items()},
        gate=tracker.gate, same_pen_divider=tracker.divider,
        stabilization=dict(raw_fields=["x", "y"], display_fields=["display_x", "display_y"],
                           stationary_deadband=DEADBAND, stationary_max_step_per_sample=STATIONARY_MAX_STEP),
        tracking=dict(local_max_missed_samples=MAX_LOCAL_MISSED, new_single_hits=tracker.single_hits,
                      new_pair_hits=tracker.pair_hits, last_seen_retention="through_end_of_clip",
                      alias_merges=tracker.aliases),
        filtering=dict(ignore_regions=str(REGIONS.relative_to(ROOT)), rejected=rejected_totals,
                       supported_weak_observations=supported_totals, accepted_multiscale_observations=multiscale_totals),
        results={"pose": diagnostic}, elapsed_seconds=round(perf_counter()-started, 1),
        limitations=[
            "Relative two-pen geometry estimated from images; 0–1 coordinates have no metric scale.",
            "Torso and box estimates are combined and corrected towards the floor along estimated camera rays.",
            "Hoof groups constrain the estimate when both ends of the animal are visible.",
            "Cross-view floor alignment uses static image features, and body height fractions are empirical.",
            "Local tracks use predicted box motion and one-to-one assignment with IoU and pose shape.",
            "Each global track has at most one current observation per camera. Last-seen positions are frozen.",
            "Display coordinates are stabilized per ID after association. Raw coordinates are saved for analysis.",
            "The run assumes a fixed group in the two pens. Track count and assignments are inferred from the footage.",
            "Persistent novel observations can create tracks. A pig never detected in either camera has no position.",
        ],
    )
    (output / "bao_cao.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=0, help="Limit to the first samples for a short preview")
    args = parser.parse_args()
    if args.max_samples < 0:
        parser.error("--max-samples must be non-negative")
    main(args.output, args.max_samples)
