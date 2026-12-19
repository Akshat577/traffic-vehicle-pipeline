"""Command-line entry point for traffic video inference."""

from __future__ import annotations

import argparse
import csv
import math
import tempfile
from pathlib import Path

from pipeline.core import (
    Box,
    VehicleAccumulator,
    associate_plate,
    confidence_value,
)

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


def process_video(
    video_path: Path,
    output_path: Path,
    *,
    plate_stride: int = 5,
    max_seconds: float | None = None,
) -> int:
    if plate_stride < 1:
        raise ValueError("plate_stride must be at least 1")
    if max_seconds is not None and (
        not math.isfinite(max_seconds) or max_seconds <= 0
    ):
        raise ValueError("max_seconds must be greater than 0")
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    import cv2
    import torch
    from fast_alpr import ALPR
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
        alpr = ALPR(ocr_device="cpu")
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
                for prediction in alpr.predict(frame):
                    detection = prediction.detection
                    plate_box = detection.bounding_box
                    plate_track_id = associate_plate(
                        Box(plate_box.x1, plate_box.y1, plate_box.x2, plate_box.y2),
                        vehicles,
                    )
                    if plate_track_id is None or prediction.ocr is None:
                        continue
                    accumulator.observe_plate(
                        plate_track_id,
                        prediction.ocr.text,
                        confidence_value(prediction.ocr.confidence),
                    )
            frame_index += 1
    finally:
        capture.release()

    rows = accumulator.rows()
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
    )
    print(f"Wrote {count} vehicle rows to {args.output.resolve()}")


if __name__ == "__main__":
    main()
