import json

from pipeline.benchmark import read_ground_truth


def test_lmv_lp_annotations_become_one_ground_truth_row_per_vehicle(tmp_path):
    annotations = tmp_path / "jsons"
    annotations.mkdir()
    (annotations / "frame1.json").write_text(
        json.dumps(
            {
                "7": {"licNumber": "测-TEST1"},
                "9": {"licNumber": ""},
            }
        ),
        encoding="utf-8",
    )
    (annotations / "frame2.json").write_text(
        json.dumps(
            {
                "7": {"licNumber": "测TEST1"},
                "9": {"licNumber": "SYNTHETIC9"},
            }
        ),
        encoding="utf-8",
    )

    rows = read_ground_truth(annotations, fps=10)

    assert rows == [
        {
            "vehicle_class": "car",
            "plate_text": "测TEST1",
            "first_seen_seconds": 0.0,
        },
        {
            "vehicle_class": "car",
            "plate_text": "SYNTHETIC9",
            "first_seen_seconds": 0.0,
        },
    ]
