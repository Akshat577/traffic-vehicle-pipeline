"""Command-line entry point for traffic video inference."""

from __future__ import annotations

import argparse
import csv
import math
import tempfile
import time
from pathlib import Path
from typing import Any

from pipeline.core import (
    PLATE_VOTING_MODES,
    Box,
    VehicleAccumulator,
    associate_plate,
)
from pipeline.recognizers import (
    DEFAULT_PLATE_DETECTOR_MODEL,
    DEFAULT_PLATE_OCR_MODEL,
    PlateRead,
    create_plate_reader,
)

COCO_VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
CSV_COLUMNS = ("vehicle_class", "plate_text", "first_seen_seconds")

DEFAULT_DETECTOR_MODEL = "yolo11s.pt"
DEFAULT_IMGSZ = 960
DEFAULT_PLATE_STRIDE = 10
DEFAULT_MIN_CROP_WIDTH = 96
DEFAULT_MIN_CROP_HEIGHT = 72
DEFAULT_MIN_PLATE_CONF = 0.7
DEFAULT_MIN_PLATE_CHARS = 4
DEFAULT_MAX_PLATE_READS_PER_TRACK = 5
DEFAULT_PLATE_VOTING = "consensus"


def write_results(output_path: Path, rows: list[dict[str, str | float]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=output_path.parent,
            delete=False,
        ) as output_file:
            temporary_path = Path(output_file.name)
            writer = csv.DictWriter(output_file, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        **row,
                        "first_seen_seconds": f"{float(row['first_seen_seconds']):.3f}",
                    }
                )
        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def read_plate_detections(
    frame: Any,
    vehicles: list[tuple[int, Box]],
    plate_reader: Any,
    plate_input: str,
    *,
    min_crop_width: int = 0,
    min_crop_height: int = 0,
) -> list[PlateRead]:
    """Run plate recognition on full frame or vehicle crops and return frame-coordinate reads."""
    return [
        reading
        for _, reading in read_plate_detections_with_tracks(
            frame,
            vehicles,
            plate_reader,
            plate_input,
            min_crop_width=min_crop_width,
            min_crop_height=min_crop_height,
        )
    ]


def read_plate_detections_with_tracks(
    frame: Any,
    vehicles: list[tuple[int, Box]],
    plate_reader: Any,
    plate_input: str,
    *,
    min_crop_width: int = 0,
    min_crop_height: int = 0,
) -> list[tuple[int | None, PlateRead]]:
    """Run plate recognition and retain crop track attribution when available."""
    if plate_input == "full-frame":
        return [
            (associate_plate(reading.box, vehicles), reading)
            for reading in plate_reader.predict(frame)
        ]
    if plate_input != "vehicle-crops":
        raise ValueError(f"Unsupported plate input: {plate_input}")

    frame_height, frame_width = frame.shape[:2]
    unique_readings: dict[
        tuple[float, float, float, float, str], tuple[int | None, PlateRead]
    ] = {}
    for track_id, vehicle_box in vehicles:
        x1 = max(0, math.floor(vehicle_box.x1))
        y1 = max(0, math.floor(vehicle_box.y1))
        x2 = min(frame_width, math.ceil(vehicle_box.x2))
        y2 = min(frame_height, math.ceil(vehicle_box.y2))
        crop_width = x2 - x1
        crop_height = y2 - y1
        if (
            crop_width <= 0
            or crop_height <= 0
            or crop_width < min_crop_width
            or crop_height < min_crop_height
        ):
            continue
        for reading in plate_reader.predict(frame[y1:y2, x1:x2]):
            absolute_box = Box(
                reading.box.x1 + x1,
                reading.box.y1 + y1,
                reading.box.x2 + x1,
                reading.box.y2 + y1,
            )
            absolute_reading = PlateRead(
                absolute_box,
                reading.text,
                reading.confidence,
            )
            # Prefer the smallest enclosing vehicle box to guard against
            # neighboring plates caught inside an overlapping crop; otherwise
            # keep attribution with the crop's originating track.
            attributed_id = associate_plate(absolute_box, vehicles)
            if attributed_id is None:
                attributed_id = track_id
            key = (
                round(absolute_box.x1, 1),
                round(absolute_box.y1, 1),
                round(absolute_box.x2, 1),
                round(absolute_box.y2, 1),
                reading.text,
            )
            previous = unique_readings.get(key)
            if previous is None or reading.confidence > previous[1].confidence:
                unique_readings[key] = (attributed_id, absolute_reading)
    return list(unique_readings.values())


def _reset_tracker_ids() -> None:
    try:
        from ultralytics.trackers.basetrack import BaseTrack

        BaseTrack.reset_id()
    except (ImportError, AttributeError):
        pass


def process_video(
    video_path: Path,
    output_path: Path,
    *,
    plate_stride: int = DEFAULT_PLATE_STRIDE,
    max_seconds: float | None = None,
    plate_engine: str = "fastalpr",
    min_track_seconds: float = 1 / 3,
    plate_input: str = "vehicle-crops",
    detector_model: str = DEFAULT_DETECTOR_MODEL,
    imgsz: int = DEFAULT_IMGSZ,
    plate_detector_model: str = DEFAULT_PLATE_DETECTOR_MODEL,
    ocr_model: str = DEFAULT_PLATE_OCR_MODEL,
    min_crop_width: int = DEFAULT_MIN_CROP_WIDTH,
    min_crop_height: int = DEFAULT_MIN_CROP_HEIGHT,
    min_plate_conf: float = DEFAULT_MIN_PLATE_CONF,
    min_plate_chars: int = DEFAULT_MIN_PLATE_CHARS,
    max_plate_reads_per_track: int = DEFAULT_MAX_PLATE_READS_PER_TRACK,
    plate_voting: str = DEFAULT_PLATE_VOTING,
    progress_every_seconds: float = 10.0,
) -> int:
    if plate_stride < 1:
        raise ValueError("plate_stride must be at least 1")
    if plate_engine not in {"fastalpr", "hyperlpr3"}:
        raise ValueError(f"Unsupported plate-recognition engine: {plate_engine}")
    if plate_input not in {"full-frame", "vehicle-crops"}:
        raise ValueError(f"Unsupported plate input: {plate_input}")
    if plate_voting not in PLATE_VOTING_MODES:
        raise ValueError(f"Unsupported plate voting mode: {plate_voting}")
    if imgsz < 32:
        raise ValueError("imgsz must be at least 32")
    if min_crop_width < 0 or min_crop_height < 0:
        raise ValueError("minimum crop dimensions cannot be negative")
    if not math.isfinite(min_plate_conf) or not 0.0 <= min_plate_conf <= 1.0:
        raise ValueError("min_plate_conf must be between 0 and 1")
    if min_plate_chars < 1:
        raise ValueError("min_plate_chars must be at least 1")
    if max_plate_reads_per_track < 0:
        raise ValueError("max_plate_reads_per_track cannot be negative")
    if max_seconds is not None and (
        not math.isfinite(max_seconds) or max_seconds <= 0
    ):
        raise ValueError("max_seconds must be greater than 0")
    if not math.isfinite(min_track_seconds) or min_track_seconds < 0:
        raise ValueError("min_track_seconds must be finite and non-negative")
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    import cv2
    import torch
    from ultralytics import YOLO

    started_at = time.perf_counter()
    capture = cv2.VideoCapture(str(video_path))
    frame_index = 0
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video reports an invalid frame rate")

        if torch.cuda.is_available():
            device: int | str = 0
        elif (
            getattr(torch.backends, "mps", None) is not None
            and torch.backends.mps.is_available()
        ):
            device = "mps"
        else:
            device = "cpu"

        _reset_tracker_ids()
        detector = YOLO(detector_model)
        plate_reader = create_plate_reader(
            plate_engine,
            detector_model=plate_detector_model,
            ocr_model=ocr_model,
            ocr_device="auto",
        )
        accumulator = VehicleAccumulator()
        last_log_time = started_at
        while True:
            success, frame = capture.read()
            if not success:
                break
            timestamp = frame_index / fps
            if max_seconds is not None and timestamp >= max_seconds:
                break

            tracked = detector.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=list(COCO_VEHICLE_CLASSES),
                imgsz=imgsz,
                device=device,
                verbose=False,
            )[0]
            vehicles: list[tuple[int, Box]] = []
            boxes = tracked.boxes
            if boxes is not None and boxes.id is not None:
                coordinates = boxes.xyxy.cpu().tolist()
                class_ids = boxes.cls.cpu().tolist()
                track_ids = boxes.id.cpu().tolist()
                for coordinates_xyxy, class_id, track_id in zip(
                    coordinates, class_ids, track_ids, strict=True
                ):
                    category = COCO_VEHICLE_CLASSES.get(int(class_id))
                    if category is None:
                        continue
                    vehicle_box = Box(*map(float, coordinates_xyxy))
                    track_id = int(track_id)
                    accumulator.observe_vehicle(track_id, category, timestamp)
                    vehicles.append((track_id, vehicle_box))

            if vehicles and frame_index % plate_stride == 0:
                plate_candidates = (
                    [
                        (tid, box)
                        for tid, box in vehicles
                        if max_plate_reads_per_track == 0
                        or accumulator.accepted_plate_count(tid) < max_plate_reads_per_track
                    ]
                    if plate_input == "vehicle-crops"
                    else vehicles
                )
                attributed_readings = (
                    read_plate_detections_with_tracks(
                        frame,
                        plate_candidates,
                        plate_reader,
                        plate_input,
                        min_crop_width=min_crop_width,
                        min_crop_height=min_crop_height,
                    )
                    if plate_candidates
                    else []
                )
                for plate_track_id, reading in attributed_readings:
                    if plate_track_id is None:
                        continue
                    accumulator.observe_plate(
                        plate_track_id,
                        reading.text,
                        reading.confidence,
                        min_confidence=min_plate_conf,
                        min_chars=min_plate_chars,
                    )
            frame_index += 1
            now = time.perf_counter()
            if progress_every_seconds > 0 and (now - last_log_time) >= progress_every_seconds:
                elapsed = now - started_at
                print(
                    f"Processed {frame_index} frames ({timestamp:.1f}s video) "
                    f"in {elapsed:.1f}s ({frame_index / elapsed:.1f} FPS)",
                    flush=True,
                )
                last_log_time = now
    finally:
        capture.release()

    min_frames = math.ceil(fps * min_track_seconds)
    rows = accumulator.rows(min_frames=min_frames, plate_voting=plate_voting)
    write_results(output_path, rows)
    elapsed = max(1e-6, time.perf_counter() - started_at)
    plates_nonempty = sum(bool(row["plate_text"]) for row in rows)
    print(
        f"Done: {frame_index} frames in {elapsed:.1f}s "
        f"({frame_index / elapsed:.1f} FPS, device={device}, "
        f"detector={detector_model}@{imgsz}) -> "
        f"{len(rows)} vehicles ({plates_nonempty} with plate text)",
        flush=True,
    )
    return len(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Count tracked vehicles and recognize their number plates."
    )
    parser.add_argument("--video", type=Path, required=True, help="Input video path")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results.csv"),
        help="CSV output path (default: ./results.csv)",
    )
    parser.add_argument(
        "--detector-model",
        default=DEFAULT_DETECTOR_MODEL,
        help=f"Ultralytics detector weights (default: {DEFAULT_DETECTOR_MODEL})",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMGSZ,
        help=f"Vehicle detector inference size (default: {DEFAULT_IMGSZ})",
    )
    parser.add_argument(
        "--plate-stride",
        type=int,
        default=DEFAULT_PLATE_STRIDE,
        help=f"Run plate detection every N frames (default: {DEFAULT_PLATE_STRIDE})",
    )
    parser.add_argument(
        "--plate-engine",
        choices=("fastalpr", "hyperlpr3"),
        default="fastalpr",
        help="Use global Latin OCR or Chinese-plate OCR (default: fastalpr)",
    )
    parser.add_argument(
        "--plate-detector-model",
        default=DEFAULT_PLATE_DETECTOR_MODEL,
        help=f"FastALPR plate detector model (default: {DEFAULT_PLATE_DETECTOR_MODEL})",
    )
    parser.add_argument(
        "--ocr-model",
        default=DEFAULT_PLATE_OCR_MODEL,
        help=f"FastALPR OCR model (default: {DEFAULT_PLATE_OCR_MODEL})",
    )
    parser.add_argument(
        "--min-track-seconds",
        type=float,
        default=1 / 3,
        help="Discard tracks seen for less than this duration (default: 0.333)",
    )
    parser.add_argument(
        "--plate-input",
        choices=("vehicle-crops", "full-frame"),
        default="vehicle-crops",
        help="Run plate recognition on each vehicle crop (default) or full frame",
    )
    parser.add_argument(
        "--min-crop-width",
        type=int,
        default=DEFAULT_MIN_CROP_WIDTH,
        help=f"Skip plate OCR on crops narrower than N px (default: {DEFAULT_MIN_CROP_WIDTH})",
    )
    parser.add_argument(
        "--min-crop-height",
        type=int,
        default=DEFAULT_MIN_CROP_HEIGHT,
        help=f"Skip plate OCR on crops shorter than N px (default: {DEFAULT_MIN_CROP_HEIGHT})",
    )
    parser.add_argument(
        "--min-plate-conf",
        type=float,
        default=DEFAULT_MIN_PLATE_CONF,
        help=f"Discard OCR reads below this mean confidence (default: {DEFAULT_MIN_PLATE_CONF})",
    )
    parser.add_argument(
        "--min-plate-chars",
        type=int,
        default=DEFAULT_MIN_PLATE_CHARS,
        help=f"Discard normalized OCR strings shorter than N chars (default: {DEFAULT_MIN_PLATE_CHARS})",
    )
    parser.add_argument(
        "--max-plate-reads-per-track",
        type=int,
        default=DEFAULT_MAX_PLATE_READS_PER_TRACK,
        help=(
            "Stop querying plate OCR for a track after N accepted reads; "
            f"0 disables early stop (default: {DEFAULT_MAX_PLATE_READS_PER_TRACK})"
        ),
    )
    parser.add_argument(
        "--plate-voting",
        choices=tuple(sorted(PLATE_VOTING_MODES)),
        default=DEFAULT_PLATE_VOTING,
        help=f"Multi-frame plate aggregation mode (default: {DEFAULT_PLATE_VOTING})",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        help="Optionally stop after this many seconds of video",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    count = process_video(
        args.video,
        args.output,
        plate_stride=args.plate_stride,
        max_seconds=args.max_seconds,
        plate_engine=args.plate_engine,
        min_track_seconds=args.min_track_seconds,
        plate_input=args.plate_input,
        detector_model=args.detector_model,
        imgsz=args.imgsz,
        plate_detector_model=args.plate_detector_model,
        ocr_model=args.ocr_model,
        min_crop_width=args.min_crop_width,
        min_crop_height=args.min_crop_height,
        min_plate_conf=args.min_plate_conf,
        min_plate_chars=args.min_plate_chars,
        max_plate_reads_per_track=args.max_plate_reads_per_track,
        plate_voting=args.plate_voting,
    )
    print(f"Wrote {count} vehicle rows to {args.output.resolve()}")


if __name__ == "__main__":
    main()
