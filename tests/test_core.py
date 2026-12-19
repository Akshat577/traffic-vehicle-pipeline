import csv

from pipeline.core import (
    Box,
    VehicleAccumulator,
    associate_plate,
    confidence_value,
    normalize_plate_text,
)
from pipeline.run import write_results


def test_accumulator_keeps_one_row_and_aggregates_track_votes():
    accumulator = VehicleAccumulator()
    accumulator.observe_vehicle(12, "car", 2.0)
    accumulator.observe_vehicle(12, "truck", 1.5)
    accumulator.observe_vehicle(12, "car", 3.0)
    accumulator.observe_plate(12, "ab 123-cd", 0.6)
    accumulator.observe_plate(12, "AB123CD", 0.7)
    accumulator.observe_plate(12, "", 1.0)

    assert accumulator.rows() == [
        {
            "vehicle_class": "car",
            "plate_text": "AB123CD",
            "first_seen_seconds": 1.5,
        }
    ]


def test_accumulator_rejects_non_target_classes():
    accumulator = VehicleAccumulator()

    try:
        accumulator.observe_vehicle(1, "bicycle", 0.0)
    except ValueError as error:
        assert "Unsupported vehicle class" in str(error)
    else:
        raise AssertionError("Expected unsupported classes to be rejected")


def test_plate_is_assigned_to_smallest_enclosing_vehicle():
    vehicles = [
        (1, Box(0, 0, 200, 200)),
        (2, Box(20, 20, 100, 100)),
    ]

    assert associate_plate(Box(40, 70, 60, 80), vehicles) == 2
    assert associate_plate(Box(220, 220, 240, 240), vehicles) is None


def test_confidence_value_handles_missing_and_token_scores():
    assert confidence_value(None) == 0.0
    assert confidence_value([]) == 0.0
    assert confidence_value([0.6, 0.8]) == 0.7
    assert confidence_value(0.9) == 0.9


def test_plate_normalization_preserves_unicode_letters_and_digits():
    assert normalize_plate_text("京-ab 123") == "京AB123"


def test_results_csv_uses_required_columns_and_order(tmp_path):
    output = tmp_path / "results.csv"
    write_results(
        output,
        [
            {
                "vehicle_class": "car",
                "plate_text": "",
                "first_seen_seconds": 1.23456,
            }
        ],
    )

    with output.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        assert reader.fieldnames == [
            "vehicle_class",
            "plate_text",
            "first_seen_seconds",
        ]
        assert next(reader) == {
            "vehicle_class": "car",
            "plate_text": "",
            "first_seen_seconds": "1.235",
        }
