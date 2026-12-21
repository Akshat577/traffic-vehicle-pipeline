"""Evaluate the plate-recognition adapter on openalpr/benchmarks end-to-end sets."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from pipeline.core import edit_distance, normalize_plate_text
from pipeline.recognizers import (
    DEFAULT_PLATE_DETECTOR_MODEL,
    DEFAULT_PLATE_OCR_MODEL,
    create_plate_reader,
)

DEFAULT_REGIONS = ("us", "eu", "br")


def load_openalpr_samples(
    dataset_root: Path, regions: tuple[str, ...] = DEFAULT_REGIONS
) -> list[tuple[str, Path, str]]:
    """Load (region, image_path, normalized_plate) tuples from openalpr/benchmarks."""
    endtoend_root = (
        dataset_root / "endtoend"
        if (dataset_root / "endtoend").is_dir()
        else dataset_root
    )
    samples: list[tuple[str, Path, str]] = []
    for region in regions:
        region_dir = endtoend_root / region
        if not region_dir.is_dir():
            raise FileNotFoundError(f"Missing region directory: {region_dir}")
        for label_path in sorted(region_dir.glob("*.txt")):
            lines = [
                line.strip()
                for line in label_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if not lines:
                continue
            parts = lines[0].split()
            if len(parts) < 6:
                continue
            image_path = region_dir / parts[0]
            ground_truth = normalize_plate_text(parts[-1])
            if image_path.is_file() and ground_truth:
                samples.append((region, image_path, ground_truth))
    if not samples:
        raise ValueError(f"No labeled plate samples found under {endtoend_root}")
    return samples


def summarize_predictions(
    records: list[tuple[str, str, float, str]],
    *,
    min_plate_conf: float = 0.0,
    min_plate_chars: int = 1,
) -> dict[str, Any]:
    """Compute aggregate metrics without exposing raw plate text."""
    regions = sorted({region for region, _, _, _ in records})
    groups: dict[str, list[tuple[str, str, float, str]]] = {
        region: [item for item in records if item[0] == region] for region in regions
    }
    groups["all"] = records

    result: dict[str, Any] = {}
    for name, items in groups.items():
        total = len(items)
        kept = [
            (pred, gt)
            for _, pred, conf, gt in items
            if pred and conf >= min_plate_conf and len(pred) >= min_plate_chars
        ]
        exact = sum(pred == gt for pred, gt in kept)
        total_chars = sum(len(gt) for _, _, _, gt in items)
        total_edits = sum(
            edit_distance(
                pred if (pred and conf >= min_plate_conf and len(pred) >= min_plate_chars) else "",
                gt,
            )
            for _, pred, conf, gt in items
        )
        read_chars = sum(len(gt) for _, gt in kept)
        read_edits = sum(edit_distance(pred, gt) for pred, gt in kept)
        result[name] = {
            "samples": total,
            "reads": len(kept),
            "read_coverage": len(kept) / total if total else None,
            "exact_matches": exact,
            "exact_match_rate": exact / total if total else None,
            "exact_match_given_read": exact / len(kept) if kept else None,
            "cer": total_edits / total_chars if total_chars else None,
            "cer_given_read": read_edits / read_chars if read_chars else None,
        }

    substitutions: Counter[str] = Counter()
    same_length_errors = 0
    length_mismatch_errors = 0
    missed = 0
    for _, pred, conf, gt in records:
        accepted = pred if (pred and conf >= min_plate_conf and len(pred) >= min_plate_chars) else ""
        if not accepted:
            missed += 1
        elif accepted != gt:
            if len(accepted) == len(gt):
                same_length_errors += 1
                for ref_char, pred_char in zip(gt, accepted, strict=True):
                    if ref_char != pred_char:
                        substitutions[f"{ref_char}->{pred_char}"] += 1
            else:
                length_mismatch_errors += 1
    result["error_breakdown"] = {
        "missed_or_filtered": missed,
        "same_length_substitution_errors": same_length_errors,
        "length_mismatch_errors": length_mismatch_errors,
        "top_substitutions": substitutions.most_common(10),
    }
    return result


def run_plate_eval(
    dataset_root: Path,
    *,
    regions: tuple[str, ...] = DEFAULT_REGIONS,
    plate_detector_model: str = DEFAULT_PLATE_DETECTOR_MODEL,
    ocr_model: str = DEFAULT_PLATE_OCR_MODEL,
    min_plate_conf: float = 0.0,
    min_plate_chars: int = 1,
    ocr_device: str = "auto",
) -> dict[str, Any]:
    import cv2

    samples = load_openalpr_samples(dataset_root, regions=regions)
    images = [(region, cv2.imread(str(path)), gt) for region, path, gt in samples]
    images = [(region, img, gt) for region, img, gt in images if img is not None]
    reader = create_plate_reader(
        "fastalpr",
        detector_model=plate_detector_model,
        ocr_model=ocr_model,
        ocr_device=ocr_device,
    )

    records: list[tuple[str, str, float, str]] = []
    started_at = time.perf_counter()
    for region, image, ground_truth in images:
        best_text = ""
        best_conf = -1.0
        for reading in reader.predict(image):
            normalized = normalize_plate_text(reading.text)
            if normalized and reading.confidence > best_conf:
                best_text = normalized
                best_conf = reading.confidence
        records.append((region, best_text, max(0.0, best_conf), ground_truth))
    elapsed = time.perf_counter() - started_at

    summary = summarize_predictions(
        records,
        min_plate_conf=min_plate_conf,
        min_plate_chars=min_plate_chars,
    )
    summary["config"] = {
        "dataset": "openalpr/benchmarks endtoend",
        "regions": list(regions),
        "plate_detector_model": plate_detector_model,
        "ocr_model": ocr_model,
        "ocr_device": getattr(reader, "ocr_device", ocr_device),
        "providers": getattr(reader, "providers", []),
        "min_plate_conf": min_plate_conf,
        "min_plate_chars": min_plate_chars,
        "elapsed_seconds": round(elapsed, 2),
        "avg_ms_per_image": round(elapsed * 1000 / len(images), 2) if images else None,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Path to cloned openalpr/benchmarks repository (or its endtoend/ dir)",
    )
    parser.add_argument(
        "--regions",
        nargs="+",
        default=list(DEFAULT_REGIONS),
        choices=DEFAULT_REGIONS,
    )
    parser.add_argument("--plate-detector-model", default=DEFAULT_PLATE_DETECTOR_MODEL)
    parser.add_argument("--ocr-model", default=DEFAULT_PLATE_OCR_MODEL)
    parser.add_argument("--min-plate-conf", type=float, default=0.7)
    parser.add_argument("--min-plate-chars", type=int, default=4)
    parser.add_argument("--ocr-device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    metrics = run_plate_eval(
        args.dataset_root,
        regions=tuple(args.regions),
        plate_detector_model=args.plate_detector_model,
        ocr_model=args.ocr_model,
        min_plate_conf=args.min_plate_conf,
        min_plate_chars=args.min_plate_chars,
        ocr_device=args.ocr_device,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
