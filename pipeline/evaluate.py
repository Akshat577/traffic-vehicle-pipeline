"""Evaluate output CSVs against manually annotated vehicle events."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from pipeline.core import VEHICLE_CLASSES, normalize_plate_text

REQUIRED_COLUMNS = ("vehicle_class", "plate_text", "first_seen_seconds")


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not set(REQUIRED_COLUMNS).issubset(
            reader.fieldnames
        ):
            raise ValueError(f"{path} must contain columns: {', '.join(REQUIRED_COLUMNS)}")
        rows: list[dict[str, Any]] = []
        for line_number, row in enumerate(reader, start=2):
            vehicle_class = row["vehicle_class"]
            if vehicle_class not in VEHICLE_CLASSES:
                raise ValueError(
                    f"{path}:{line_number}: invalid vehicle_class {vehicle_class!r}"
                )
            try:
                first_seen = float(row["first_seen_seconds"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{path}:{line_number}: first_seen_seconds must be numeric"
                ) from error
            if first_seen < 0:
                raise ValueError(f"{path}:{line_number}: first_seen_seconds cannot be negative")
            rows.append(
                {
                    "vehicle_class": vehicle_class,
                    "plate_text": row["plate_text"] or "",
                    "first_seen_seconds": first_seen,
                }
            )
    return rows


def match_by_time(
    predictions: list[dict[str, Any]],
    truth: list[dict[str, Any]],
    tolerance_seconds: float,
) -> list[tuple[int, int]]:
    """Find an order-preserving maximum-cardinality match by first-seen time."""
    predictions = sorted(
        enumerate(predictions), key=lambda item: item[1]["first_seen_seconds"]
    )
    truth = sorted(enumerate(truth), key=lambda item: item[1]["first_seen_seconds"])
    pred_count, truth_count = len(predictions), len(truth)
    scores = [[(0, 0.0) for _ in range(truth_count + 1)] for _ in range(pred_count + 1)]
    decisions = [["" for _ in range(truth_count + 1)] for _ in range(pred_count + 1)]

    for pred_index in range(1, pred_count + 1):
        decisions[pred_index][0] = "prediction"
    for truth_index in range(1, truth_count + 1):
        decisions[0][truth_index] = "truth"

    for pred_index in range(1, pred_count + 1):
        pred_time = predictions[pred_index - 1][1]["first_seen_seconds"]
        for truth_index in range(1, truth_count + 1):
            truth_time = truth[truth_index - 1][1]["first_seen_seconds"]
            candidates = [
                (scores[pred_index - 1][truth_index], "prediction", 1),
                (scores[pred_index][truth_index - 1], "truth", 0),
            ]
            difference = abs(pred_time - truth_time)
            if difference <= tolerance_seconds:
                matches, cost = scores[pred_index - 1][truth_index - 1]
                candidates.insert(0, ((matches + 1, cost + difference), "match", 2))
            score, decision, _ = max(
                candidates, key=lambda item: (item[0][0], -item[0][1], item[2])
            )
            scores[pred_index][truth_index] = score
            decisions[pred_index][truth_index] = decision

    matched: list[tuple[int, int]] = []
    pred_index, truth_index = pred_count, truth_count
    while pred_index and truth_index:
        decision = decisions[pred_index][truth_index]
        if decision == "match":
            matched.append(
                (predictions[pred_index - 1][0], truth[truth_index - 1][0])
            )
            pred_index -= 1
            truth_index -= 1
        elif decision == "prediction":
            pred_index -= 1
        else:
            truth_index -= 1
    matched.reverse()
    return matched


def evaluate(
    predictions: list[dict[str, Any]],
    truth: list[dict[str, Any]],
    tolerance_seconds: float = 1.0,
) -> dict[str, Any]:
    if not math.isfinite(tolerance_seconds) or tolerance_seconds < 0:
        raise ValueError("tolerance_seconds must be finite and non-negative")
    matched = match_by_time(predictions, truth, tolerance_seconds)
    true_positives = len(matched)
    precision = true_positives / len(predictions) if predictions else None
    recall = true_positives / len(truth) if truth else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else (0.0 if precision is not None and recall is not None else None)
    )
    class_correct = sum(
        predictions[pred_index]["vehicle_class"]
        == truth[truth_index]["vehicle_class"]
        for pred_index, truth_index in matched
    )
    plate_pairs = [
        (predictions[pred_index], truth[truth_index])
        for pred_index, truth_index in matched
        if truth[truth_index]["plate_text"].strip()
    ]
    plate_reads = sum(
        bool(normalize_plate_text(prediction["plate_text"]))
        for prediction, _ in plate_pairs
    )
    plate_correct = sum(
        bool(normalize_plate_text(reference["plate_text"]))
        and normalize_plate_text(prediction["plate_text"])
        == normalize_plate_text(reference["plate_text"])
        for prediction, reference in plate_pairs
    )
    return {
        "predicted_vehicles": len(predictions),
        "ground_truth_vehicles": len(truth),
        "matched_vehicles": true_positives,
        "count_precision": precision,
        "count_recall": recall,
        "count_f1": f1,
        "class_accuracy": class_correct / true_positives if true_positives else None,
        "plate_exact_match_rate": (
            plate_correct / len(plate_pairs) if plate_pairs else None
        ),
        "plate_evaluated_vehicles": len(plate_pairs),
        "plate_reads": plate_reads,
        "plate_read_coverage": plate_reads / len(plate_pairs) if plate_pairs else None,
        "time_tolerance_seconds": tolerance_seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument(
        "--time-tolerance",
        type=float,
        default=1.0,
        help="Maximum first-seen time difference for a match (default: 1 second)",
    )
    args = parser.parse_args()
    metrics = evaluate(
        read_rows(args.predictions),
        read_rows(args.ground_truth),
        tolerance_seconds=args.time_tolerance,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
