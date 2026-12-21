"""Dependency-light aggregation and geometry for the video pipeline."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

VEHICLE_CLASSES = frozenset({"car", "motorcycle", "bus", "truck"})


def normalize_plate_text(text: str) -> str:
    return "".join(character for character in text.upper() if character.isalnum())


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def contains_center(self, other: Box) -> bool:
        center_x = (other.x1 + other.x2) / 2
        center_y = (other.y1 + other.y2) / 2
        return self.x1 <= center_x <= self.x2 and self.y1 <= center_y <= self.y2


@dataclass
class VehicleRecord:
    track_id: int
    first_seen_seconds: float
    class_votes: Counter[str] = field(default_factory=Counter)
    plate_votes: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))

    def vehicle_class(self) -> str:
        return max(self.class_votes, key=self.class_votes.get)

    def plate_text(self) -> str:
        if not self.plate_votes:
            return ""
        return max(
            self.plate_votes,
            key=lambda text: (sum(self.plate_votes[text]), len(self.plate_votes[text])),
        )


class VehicleAccumulator:
    """Combine per-frame track observations into one row per track."""

    def __init__(self) -> None:
        self._records: dict[int, VehicleRecord] = {}

    def observe_vehicle(
        self, track_id: int, vehicle_class: str, first_seen_seconds: float
    ) -> None:
        if vehicle_class not in VEHICLE_CLASSES:
            raise ValueError(f"Unsupported vehicle class: {vehicle_class}")
        record = self._records.get(track_id)
        if record is None:
            record = VehicleRecord(track_id, first_seen_seconds)
            self._records[track_id] = record
        else:
            record.first_seen_seconds = min(record.first_seen_seconds, first_seen_seconds)
        record.class_votes[vehicle_class] += 1

    def observe_plate(self, track_id: int, text: str, confidence: float) -> None:
        record = self._records.get(track_id)
        normalized = normalize_plate_text(text)
        if record is None or not normalized:
            return
        record.plate_votes[normalized].append(max(0.0, confidence))

    def rows(self, min_frames: int = 0) -> list[dict[str, str | float]]:
        if min_frames < 0:
            raise ValueError("min_frames cannot be negative")
        return [
            {
                "vehicle_class": record.vehicle_class(),
                "plate_text": record.plate_text(),
                "first_seen_seconds": record.first_seen_seconds,
            }
            for record in sorted(
                self._records.values(),
                key=lambda item: (item.first_seen_seconds, item.track_id),
            )
            if sum(record.class_votes.values()) >= min_frames
        ]


def associate_plate(
    plate_box: Box, vehicles: list[tuple[int, Box]]
) -> int | None:
    """Return the smallest enclosing vehicle track for a detected plate."""
    candidates = [
        (box.area, track_id)
        for track_id, box in vehicles
        if box.contains_center(plate_box)
    ]
    if not candidates:
        return None
    return min(candidates)[1]


def confidence_value(confidence: float | list[float] | None) -> float:
    if confidence is None:
        return 0.0
    if isinstance(confidence, list):
        return sum(confidence) / len(confidence) if confidence else 0.0
    return float(confidence)
