"""Dependency-light aggregation and geometry for the video pipeline."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

VEHICLE_CLASSES = frozenset({"car", "motorcycle", "bus", "truck"})
PLATE_VOTING_MODES = frozenset({"consensus", "exact"})


def normalize_plate_text(text: str) -> str:
    return "".join(character for character in text.upper() if character.isalnum())


def edit_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    dp = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        previous = dp[0]
        dp[0] = i
        for j, char_b in enumerate(b, start=1):
            current = dp[j]
            dp[j] = min(
                dp[j] + 1,
                dp[j - 1] + 1,
                previous + (char_a != char_b),
            )
            previous = current
    return dp[-1]


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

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

    def plate_text(self, voting: str = "consensus") -> str:
        if voting not in PLATE_VOTING_MODES:
            raise ValueError(f"Unsupported plate voting mode: {voting}")
        if not self.plate_votes:
            return ""
        if voting == "exact":
            return max(
                self.plate_votes,
                key=lambda text: (
                    sum(self.plate_votes[text]),
                    len(self.plate_votes[text]),
                    text,
                ),
            )

        # Group reads by length, choose the highest-confidence-weight length,
        # then take a confidence-weighted character vote at each position.
        by_length: dict[int, list[tuple[str, float]]] = defaultdict(list)
        for text, scores in self.plate_votes.items():
            by_length[len(text)].append((text, sum(scores)))
        counts_by_length: dict[int, int] = {
            length: sum(len(self.plate_votes[text]) for text, _ in items)
            for length, items in by_length.items()
        }
        best_length = max(
            by_length,
            key=lambda length: (
                sum(score for _, score in by_length[length]),
                counts_by_length[length],
                length,
            ),
        )
        chars: list[str] = []
        for position in range(best_length):
            char_scores: dict[str, float] = defaultdict(float)
            char_counts: Counter[str] = Counter()
            for text, scores in self.plate_votes.items():
                if len(text) != best_length:
                    continue
                char = text[position]
                char_scores[char] += sum(scores)
                char_counts[char] += len(scores)
            best_char = max(
                char_scores,
                key=lambda char: (char_scores[char], char_counts[char], char),
            )
            chars.append(best_char)
        return "".join(chars)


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

    def observe_plate(
        self,
        track_id: int,
        text: str,
        confidence: float,
        *,
        min_confidence: float = 0.0,
        min_chars: int = 1,
    ) -> bool:
        record = self._records.get(track_id)
        normalized = normalize_plate_text(text)
        score = max(0.0, float(confidence))
        if (
            record is None
            or not normalized
            or len(normalized) < min_chars
            or score < min_confidence
        ):
            return False
        record.plate_votes[normalized].append(score)
        return True

    def accepted_plate_count(self, track_id: int) -> int:
        record = self._records.get(track_id)
        if record is None:
            return 0
        return sum(len(scores) for scores in record.plate_votes.values())

    def rows(
        self, min_frames: int = 0, plate_voting: str = "consensus"
    ) -> list[dict[str, str | float]]:
        if min_frames < 0:
            raise ValueError("min_frames cannot be negative")
        if plate_voting not in PLATE_VOTING_MODES:
            raise ValueError(f"Unsupported plate voting mode: {plate_voting}")
        return [
            {
                "vehicle_class": record.vehicle_class(),
                "plate_text": record.plate_text(voting=plate_voting),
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
