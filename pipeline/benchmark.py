"""Run the pipeline against a locally downloaded LMV-LP sample sequence."""

from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from pipeline.core import normalize_plate_text
from pipeline.evaluate import evaluate, read_rows
from pipeline.recognizers import (
    DEFAULT_PLATE_DETECTOR_MODEL,
    DEFAULT_PLATE_OCR_MODEL,
)
from pipeline.run import (
    DEFAULT_DETECTOR_MODEL,
    DEFAULT_IMGSZ,
    DEFAULT_MIN_PLATE_CHARS,
    DEFAULT_MIN_PLATE_CONF,
    DEFAULT_PLATE_VOTING,
    process_video,
)


def _frame_number(path: Path) -> int:
    match = re.fullmatch(
        r"frame(\d+)\.(?:jpg|json)", path.name, flags=re.IGNORECASE
    )
    if match is None:
        raise ValueError(f"Unexpected frame filename: {path.name}")
    return int(match.group(1))


def read_ground_truth(
    annotation_dir: Path, fps: float
) -> list[dict[str, str | float]]:
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be a positive finite number")

    vehicle_first_frame: dict[str, int] = {}
    plate_votes: dict[str, Counter[str]] = defaultdict(Counter)
    annotation_files = sorted(
        annotation_dir.glob("frame*.json"), key=_frame_number
    )
    if not annotation_files:
        raise FileNotFoundError(f"No frame*.json annotations in {annotation_dir}")

    for annotation_path in annotation_files:
        frame_number = _frame_number(annotation_path)
        annotations: Any = json.loads(annotation_path.read_text(encoding="utf-8"))
        if not isinstance(annotations, dict):
            raise ValueError(f"Expected a vehicle-ID map in {annotation_path}")
        for vehicle_id, annotation in annotations.items():
            if not isinstance(annotation, dict):
                raise ValueError(f"Invalid annotation for vehicle {vehicle_id}")
            vehicle_first_frame[vehicle_id] = min(
                vehicle_first_frame.get(vehicle_id, frame_number), frame_number
            )
            plate_text = annotation.get("licNumber")
            if isinstance(plate_text, str):
                normalized = normalize_plate_text(plate_text)
                if normalized:
                    plate_votes[vehicle_id][normalized] += 1

    return [
        {
            "vehicle_class": "car",
            "plate_text": (
                max(votes, key=lambda text: (votes[text], text))
                if votes
                else ""
            ),
            "first_seen_seconds": (first_frame - 1) / fps,
        }
        for vehicle_id, first_frame in sorted(
            vehicle_first_frame.items(),
            key=lambda item: (item[1], item[0]),
        )
        for votes in (plate_votes[vehicle_id],)
    ]


def create_video(frame_dir: Path, video_path: Path, fps: float) -> int:
    import cv2

    frame_paths = sorted(frame_dir.glob("frame*.jpg"), key=_frame_number)
    if not frame_paths:
        raise FileNotFoundError(f"No frame*.jpg images in {frame_dir}")
    numbers = [_frame_number(path) for path in frame_paths]
    if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
        raise ValueError("Frame numbers must be contiguous to create the benchmark video")

    first_frame = cv2.imread(str(frame_paths[0]))
    if first_frame is None:
        raise ValueError(f"Could not read frame: {frame_paths[0]}")
    height, width = first_frame.shape[:2]
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError("Could not initialize the MP4 video writer")

    try:
        for frame_path in frame_paths:
            frame = cv2.imread(str(frame_path))
            if frame is None:
                raise ValueError(f"Could not read frame: {frame_path}")
            if frame.shape[:2] != (height, width):
                raise ValueError(f"Frame dimensions changed at {frame_path}")
            writer.write(frame)
    finally:
        writer.release()
    return len(frame_paths)


def run_benchmark(
    dataset_root: Path,
    sequence: str,
    *,
    fps: float = 30.0,
    plate_stride: int = 5,
    tolerance_seconds: float = 1.0,
    plate_engine: str = "hyperlpr3",
    min_track_seconds: float = 1 / 3,
    plate_input: str = "vehicle-crops",
    detector_model: str = DEFAULT_DETECTOR_MODEL,
    imgsz: int = DEFAULT_IMGSZ,
    plate_detector_model: str = DEFAULT_PLATE_DETECTOR_MODEL,
    ocr_model: str = DEFAULT_PLATE_OCR_MODEL,
    min_plate_conf: float = DEFAULT_MIN_PLATE_CONF,
    min_plate_chars: int = DEFAULT_MIN_PLATE_CHARS,
    plate_voting: str = DEFAULT_PLATE_VOTING,
) -> dict[str, Any]:
    sequence_parts = Path(sequence).parts
    if len(sequence_parts) != 2 or any(part in {".", ".."} for part in sequence_parts):
        raise ValueError("sequence must have the form MOVEMENT/SEQUENCE_ID")
    frame_dir = dataset_root / "videos" / sequence_parts[0] / sequence_parts[1]
    annotation_dir = dataset_root / "jsons" / sequence_parts[0] / sequence_parts[1]
    if not frame_dir.is_dir() or not annotation_dir.is_dir():
        raise FileNotFoundError(
            f"Missing video frames or annotations for sequence {sequence}"
        )

    truth = read_ground_truth(annotation_dir, fps)
    with tempfile.TemporaryDirectory(prefix="lmv_lp_evaluation_") as workdir:
        work_path = Path(workdir)
        video_path = work_path / "benchmark.mp4"
        frame_count = create_video(frame_dir, video_path, fps)
        predictions_path = work_path / "predictions.csv"
        process_video(
            video_path,
            predictions_path,
            plate_stride=plate_stride,
            plate_engine=plate_engine,
            min_track_seconds=min_track_seconds,
            plate_input=plate_input,
            detector_model=detector_model,
            imgsz=imgsz,
            plate_detector_model=plate_detector_model,
            ocr_model=ocr_model,
            min_plate_conf=min_plate_conf,
            min_plate_chars=min_plate_chars,
            plate_voting=plate_voting,
        )
        predictions = read_rows(predictions_path)
    metrics = evaluate(predictions, truth, tolerance_seconds=tolerance_seconds)
    metrics.update(
        {
            "dataset": "LMV-LP sample",
            "sequence": sequence,
            "frames": frame_count,
            "playback_fps_assumption": fps,
            "plate_engine": plate_engine,
            "detector_model": detector_model,
            "imgsz": imgsz,
            "min_track_seconds": min_track_seconds,
            "plate_input": plate_input,
            "min_plate_conf": min_plate_conf,
            "min_plate_chars": min_plate_chars,
            "plate_voting": plate_voting,
        }
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Extracted LMV-LP-Sample directory containing videos/ and jsons/",
    )
    parser.add_argument(
        "--sequence",
        default="static2move/336",
        help="Movement/sequence directory (default: static2move/336)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Synthetic playback FPS; the sample provides frames, not source video",
    )
    parser.add_argument("--detector-model", default=DEFAULT_DETECTOR_MODEL)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--plate-stride", type=int, default=5)
    parser.add_argument("--time-tolerance", type=float, default=1.0)
    parser.add_argument("--min-track-seconds", type=float, default=1 / 3)
    parser.add_argument("--plate-detector-model", default=DEFAULT_PLATE_DETECTOR_MODEL)
    parser.add_argument("--ocr-model", default=DEFAULT_PLATE_OCR_MODEL)
    parser.add_argument("--min-plate-conf", type=float, default=DEFAULT_MIN_PLATE_CONF)
    parser.add_argument("--min-plate-chars", type=int, default=DEFAULT_MIN_PLATE_CHARS)
    parser.add_argument(
        "--plate-voting",
        choices=("consensus", "exact"),
        default=DEFAULT_PLATE_VOTING,
    )
    parser.add_argument(
        "--plate-input",
        choices=("vehicle-crops", "full-frame"),
        default="vehicle-crops",
    )
    parser.add_argument(
        "--plate-engine",
        choices=("fastalpr", "hyperlpr3"),
        default="hyperlpr3",
        help="Use the Chinese-specialized engine for this sample by default",
    )
    args = parser.parse_args()
    metrics = run_benchmark(
        args.dataset_root,
        args.sequence,
        fps=args.fps,
        plate_stride=args.plate_stride,
        tolerance_seconds=args.time_tolerance,
        plate_engine=args.plate_engine,
        min_track_seconds=args.min_track_seconds,
        plate_input=args.plate_input,
        detector_model=args.detector_model,
        imgsz=args.imgsz,
        plate_detector_model=args.plate_detector_model,
        ocr_model=args.ocr_model,
        min_plate_conf=args.min_plate_conf,
        min_plate_chars=args.min_plate_chars,
        plate_voting=args.plate_voting,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
