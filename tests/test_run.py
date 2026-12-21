import csv
import sys
from types import SimpleNamespace

from pipeline import run
from pipeline.core import Box
from pipeline.recognizers import PlateRead


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def tolist(self):
        return self.values


class FakeFrame:
    shape = (100, 150, 3)

    def __init__(self):
        self.crop = None

    def __getitem__(self, selection):
        self.crop = selection
        return object()


def test_vehicle_crop_plate_boxes_are_translated_to_frame_coordinates():
    frame = FakeFrame()
    reader = SimpleNamespace(
        predict=lambda crop: [PlateRead(Box(10, 20, 30, 30), "AB123", 0.9)]
    )

    readings = run.read_plate_detections(
        frame,
        [(1, Box(-5, 10, 50, 80))],
        reader,
        "vehicle-crops",
    )

    assert frame.crop == (slice(10, 80), slice(0, 50))
    assert readings == [PlateRead(Box(10, 30, 30, 40), "AB123", 0.9)]


def test_vehicle_crop_skips_tiny_boxes():
    frame = FakeFrame()
    called = []
    reader = SimpleNamespace(
        predict=lambda crop: called.append(crop) or []
    )

    readings = run.read_plate_detections_with_tracks(
        frame,
        [(1, Box(0, 0, 30, 20)), (2, Box(10, 10, 90, 70))],
        reader,
        "vehicle-crops",
        min_crop_width=64,
        min_crop_height=48,
    )

    assert len(called) == 1
    assert frame.crop == (slice(10, 70), slice(10, 90))
    assert readings == []


def test_full_frame_plate_input_calls_reader_once_without_cropping():
    frame = object()
    expected = [PlateRead(Box(1, 2, 3, 4), "AB123", 0.8)]
    reader = SimpleNamespace(predict=lambda image: expected)

    assert (
        run.read_plate_detections(frame, [], reader, "full-frame")
        == expected
    )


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
        lambda engine, **kwargs: SimpleNamespace(predict=lambda frame: []),
    )

    video_path = tmp_path / "input.mp4"
    video_path.touch()
    output_path = tmp_path / "results.csv"

    assert (
        run.process_video(
            video_path,
            output_path,
            min_track_seconds=0,
            plate_input="full-frame",
        )
        == 1
    )
    with output_path.open(newline="", encoding="utf-8") as source:
        assert list(csv.DictReader(source)) == [
            {
                "vehicle_class": "car",
                "plate_text": "",
                "first_seen_seconds": "0.000",
            }
        ]
