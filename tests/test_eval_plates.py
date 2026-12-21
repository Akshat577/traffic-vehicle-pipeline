from pipeline.eval_plates import load_openalpr_samples, summarize_predictions


def test_load_openalpr_samples_reads_endtoend_labels(tmp_path):
    us_dir = tmp_path / "endtoend" / "us"
    us_dir.mkdir(parents=True)
    (us_dir / "sample1.jpg").write_bytes(b"img")
    (us_dir / "sample1.txt").write_text(
        "sample1.jpg\t10\t20\t50\t25\tAB-1234\n",
        encoding="utf-8",
    )

    samples = load_openalpr_samples(tmp_path, regions=("us",))

    assert samples == [("us", us_dir / "sample1.jpg", "AB1234")]


def test_summarize_predictions_computes_precision_cer_and_substitutions():
    records = [
        ("us", "AB12CD", 0.95, "AB12CD"),
        ("us", "AB12C0", 0.85, "AB12CD"),
        ("eu", "XY999", 0.40, "XY999"),
    ]

    summary = summarize_predictions(records, min_plate_conf=0.7, min_plate_chars=4)

    assert summary["all"]["samples"] == 3
    assert summary["all"]["reads"] == 2
    assert summary["all"]["exact_matches"] == 1
    assert summary["all"]["exact_match_given_read"] == 0.5
    assert summary["error_breakdown"]["missed_or_filtered"] == 1
    assert summary["error_breakdown"]["same_length_substitution_errors"] == 1
    assert summary["error_breakdown"]["top_substitutions"] == [("D->0", 1)]
