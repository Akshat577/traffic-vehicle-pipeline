import csv

import pytest

from pipeline.core import (
    Box,
    VehicleAccumulator,
    associate_plate,
    confidence_value,
    edit_distance,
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

    assert accumulator.rows(min_frames=3) == [
        {
            "vehicle_class": "car",
            "plate_text": "AB123CD",
            "first_seen_seconds": 1.5,
        }
    ]


def test_consensus_plate_voting_recovers_plate_from_single_char_errors():
    accumulator = VehicleAccumulator()
    accumulator.observe_vehicle(1, "car", 0.0)
    accumulator.observe_plate(1, "MH12AB1234", 0.85)
    accumulator.observe_plate(1, "MH12A81234", 0.80)
    accumulator.observe_plate(1, "MH12AB123A", 0.82)

    assert accumulator.rows(plate_voting="consensus")[0]["plate_text"] == "MH12AB1234"
    # With no exact duplicates, exact mode simply returns the highest single score.
    assert accumulator.rows(plate_voting="exact")[0]["plate_text"] == "MH12AB1234"


def test_consensus_plate_voting_beats_exact_when_all_frames_have_noise():
    accumulator = VehicleAccumulator()
    accumulator.observe_vehicle(1, "car", 0.0)
    # No single frame has the true plate "AB12CD", yet each character wins at its position.
    accumulator.observe_plate(1, "AB12C0", 0.80)
    accumulator.observe_plate(1, "AB128D", 0.80)
    accumulator.observe_plate(1, "A812CD", 0.80)

    assert accumulator.rows(plate_voting="consensus")[0]["plate_text"] == "AB12CD"


def test_observe_plate_filters_low_confidence_and_short_strings():
    accumulator = VehicleAccumulator()
    accumulator.observe_vehicle(1, "car", 0.0)

    assert not accumulator.observe_plate(1, "AB", 0.99, min_confidence=0.7, min_chars=4)
    assert not accumulator.observe_plate(1, "AB12CD", 0.65, min_confidence=0.7, min_chars=4)
    assert accumulator.observe_plate(1, "AB12CD", 0.75, min_confidence=0.7, min_chars=4)
    assert accumulator.accepted_plate_count(1) == 1
    assert accumulator.accepted_plate_count(999) == 0
    assert accumulator.rows()[0]["plate_text"] == "AB12CD"


def test_rows_discards_tracks_shorter_than_minimum_frames():
    accumulator = VehicleAccumulator()
    accumulator.observe_vehicle(1, "car", 0.0)
    accumulator.observe_vehicle(2, "truck", 1.0)
    accumulator.observe_vehicle(2, "truck", 1.1)

    assert accumulator.rows(min_frames=2) == [
        {
            "vehicle_class": "truck",
            "plate_text": "",
            "first_seen_seconds": 1.0,
        }
    ]


def test_rows_rejects_negative_minimum_frames_and_bad_voting():
    with pytest.raises(ValueError, match="min_frames cannot be negative"):
        VehicleAccumulator().rows(min_frames=-1)
    with pytest.raises(ValueError, match="Unsupported plate voting mode"):
        VehicleAccumulator().rows(plate_voting="unknown")


def test_accumulator_rejects_non_target_classes():
    accumulator = VehicleAccumulator()
    with pytest.raises(ValueError, match="Unsupported vehicle class"):
        accumulator.observe_vehicle(1, "bicycle", 0.0)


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


def test_edit_distance():
    assert edit_distance("", "") == 0
    assert edit_distance("ABC", "") == 3
    assert edit_distance("AB12CD", "AB12CD") == 0
    assert edit_distance("AB02CD", "ABO2CD") == 1
    assert edit_distance("KITTEN", "SITTING") == 3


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
