import csv
import sys
from types import SimpleNamespace

from pipeline import run


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def tolist(self):
        return self.values


def test_process_video_writes_tracked_vehicle_row(tmp_path, monkeypatch):
    class FakeCapture:
        def __init__(self, path):
            self.frames = iter([(True, object()), (False, None)])

        def isOpened(self):
            return True

        def get(self, property_id):
            return 30.0

        def read(self):
            return next(self.frames)

        def release(self):
            pass

    boxes = SimpleNamespace(
        xyxy=FakeTensor([[1, 2, 30, 40]]),
        cls=FakeTensor([2]),
        id=FakeTensor([7]),
    )
    detector = SimpleNamespace(
        track=lambda *args, **kwargs: [SimpleNamespace(boxes=boxes)]
    )
    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(VideoCapture=FakeCapture, CAP_PROP_FPS=5),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(
                mps=SimpleNamespace(is_available=lambda: False)
            ),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "ultralytics",
        SimpleNamespace(YOLO=lambda model_path: detector),
    )
    monkeypatch.setattr(
        run,
        "create_plate_reader",
        lambda engine: SimpleNamespace(predict=lambda frame: []),
    )

    video_path = tmp_path / "input.mp4"
    video_path.touch()
    output_path = tmp_path / "results.csv"

    assert run.process_video(video_path, output_path, min_track_seconds=0) == 1
    with output_path.open(newline="", encoding="utf-8") as source:
        assert list(csv.DictReader(source)) == [
            {
                "vehicle_class": "car",
                "plate_text": "",
                "first_seen_seconds": "0.000",
            }
        ]
