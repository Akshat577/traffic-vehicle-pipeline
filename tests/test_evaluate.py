from pipeline.evaluate import evaluate, match_by_time


def row(vehicle_class, plate_text, first_seen_seconds):
    return {
        "vehicle_class": vehicle_class,
        "plate_text": plate_text,
        "first_seen_seconds": first_seen_seconds,
    }


def test_evaluate_reports_counts_class_and_plate_accuracy():
    predictions = [
        row("car", "ab-123", 1.1),
        row("truck", "", 4.0),
        row("bus", "wrong", 8.0),
    ]
    truth = [
        row("car", "AB123", 1.0),
        row("truck", "TRK9", 4.2),
    ]

    metrics = evaluate(predictions, truth, tolerance_seconds=0.5)

    assert metrics["matched_vehicles"] == 2
    assert metrics["count_precision"] == 2 / 3
    assert metrics["count_recall"] == 1.0
    assert metrics["class_accuracy"] == 1.0
    assert metrics["plate_exact_match_rate"] == 0.5
    assert metrics["plate_exact_match_given_read"] == 1.0
    assert metrics["plate_evaluated_vehicles"] == 2
    assert metrics["plate_reads"] == 1
    assert metrics["plate_read_coverage"] == 0.5
    assert metrics["plate_cer"] == 4 / 9
    assert metrics["plate_cer_given_read"] == 0.0
    assert metrics["per_class"]["car"]["class_recall"] == 1.0
    assert metrics["per_class"]["truck"]["class_recall"] == 1.0
    assert metrics["per_class"]["bus"]["class_recall"] is None


def test_matcher_maximizes_matches_within_time_tolerance():
    predictions = [row("car", "", 0.0), row("car", "", 1.0)]
    truth = [row("car", "", 0.5), row("car", "", 1.4)]

    assert len(match_by_time(predictions, truth, tolerance_seconds=0.6)) == 2


def test_empty_inputs_produce_undefined_rates():
    metrics = evaluate([], [])

    assert metrics["count_precision"] is None
    assert metrics["count_recall"] is None
    assert metrics["count_f1"] is None
    assert metrics["class_accuracy"] is None
    assert metrics["plate_exact_match_rate"] is None
    assert metrics["plate_cer"] is None


def test_plate_comparison_supports_unicode_plate_characters():
    metrics = evaluate(
        [row("car", "京-AB123", 1.0)],
        [row("car", "京AB123", 1.0)],
    )

    assert metrics["plate_exact_match_rate"] == 1.0
    assert metrics["plate_cer"] == 0.0
