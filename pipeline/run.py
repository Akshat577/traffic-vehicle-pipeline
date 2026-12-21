"""Command-line entry point for traffic video inference."""

from __future__ import annotations

import argparse
import csv
import math
import tempfile
from pathlib import Path
from typing import Any

from pipeline.core import (
    Box,
    VehicleAccumulator,
    associate_plate,
)
from pipeline.recognizers import PlateRead, create_plate_reader

COCO_VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
CSV_COLUMNS = ("vehicle_class", "plate_text", "first_seen_seconds")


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
) -> list[PlateRead]:
    if plate_input == "full-frame":
        return plate_reader.predict(frame)
    if plate_input != "vehicle-crops":
        raise ValueError(f"Unsupported plate input: {plate_input}")

    frame_height, frame_width = frame.shape[:2]
    unique_readings: dict[tuple[float, float, float, float, str], PlateRead] = {}
    for _, vehicle_box in vehicles:
        x1 = max(0, math.floor(vehicle_box.x1))
        y1 = max(0, math.floor(vehicle_box.y1))
        x2 = min(frame_width, math.ceil(vehicle_box.x2))
        y2 = min(frame_height, math.ceil(vehicle_box.y2))
        if x1 >= x2 or y1 >= y2:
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
            key = (
                round(absolute_box.x1, 1),
                round(absolute_box.y1, 1),
                round(absolute_box.x2, 1),
                round(absolute_box.y2, 1),
                reading.text,
            )
            previous = unique_readings.get(key)
            if previous is None or reading.confidence > previous.confidence:
                unique_readings[key] = absolute_reading
    return list(unique_readings.values())


def process_video(
    video_path: Path,
    output_path: Path,
    *,
    plate_stride: int = 5,
    max_seconds: float | None = None,
    plate_engine: str = "fastalpr",
    min_track_seconds: float = 1 / 3,
    plate_input: str = "vehicle-crops",
) -> int:
    if plate_stride < 1:
        raise ValueError("plate_stride must be at least 1")
    if plate_engine not in {"fastalpr", "hyperlpr3"}:
        raise ValueError(f"Unsupported plate-recognition engine: {plate_engine}")
    if plate_input not in {"full-frame", "vehicle-crops"}:
        raise ValueError(f"Unsupported plate input: {plate_input}")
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

    capture = cv2.VideoCapture(str(video_path))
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
        detector = YOLO("yolo11n.pt")
        plate_reader = create_plate_reader(plate_engine)
        accumulator = VehicleAccumulator()
        frame_index = 0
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
                readings = read_plate_detections(
                    frame,
                    vehicles,
                    plate_reader,
                    plate_input,
                )
                for reading in readings:
                    plate_track_id = associate_plate(
                        reading.box, vehicles
                    )
                    if plate_track_id is None:
                        continue
                    accumulator.observe_plate(
                        plate_track_id,
                        reading.text,
                        reading.confidence,
                    )
            frame_index += 1
    finally:
        capture.release()

    min_frames = math.ceil(fps * min_track_seconds)
    rows = accumulator.rows(min_frames=min_frames)
    write_results(output_path, rows)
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
        "--plate-stride",
        type=int,
        default=5,
        help="Run plate detection every N frames (default: 5)",
    )
    parser.add_argument(
        "--plate-engine",
        choices=("fastalpr", "hyperlpr3"),
        default="fastalpr",
        help="Use global Latin OCR or Chinese-plate OCR (default: fastalpr)",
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
    )
    print(f"Wrote {count} vehicle rows to {args.output.resolve()}")


if __name__ == "__main__":
    main()
