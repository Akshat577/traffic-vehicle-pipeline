"""Adapters for plate-recognition backends with different output APIs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pipeline.core import Box, confidence_value


@dataclass(frozen=True)
class PlateRead:
    box: Box
    text: str
    confidence: float


class FastAlprReader:
    def __init__(self) -> None:
        from fast_alpr import ALPR

        self._model = ALPR(ocr_device="cpu")

    def predict(self, frame: Any) -> list[PlateRead]:
        readings = []
        for result in self._model.predict(frame):
            if result.ocr is None:
                continue
            box = result.detection.bounding_box
            readings.append(
                PlateRead(
                    Box(box.x1, box.y1, box.x2, box.y2),
                    result.ocr.text,
                    confidence_value(result.ocr.confidence),
                )
            )
        return readings


class HyperLPRReader:
    def __init__(self) -> None:
        import hyperlpr3 as lpr3

        self._model = lpr3.LicensePlateCatcher()

    def predict(self, frame: Any) -> list[PlateRead]:
        readings = []
        for result in self._model(frame):
            if len(result) < 4:
                raise ValueError("HyperLPR returned an incomplete plate result")
            text, confidence, _, coordinates = result[:4]
            if len(coordinates) != 4:
                raise ValueError("HyperLPR returned an invalid plate bounding box")
            readings.append(
                PlateRead(
                    Box(*map(float, coordinates)),
                    str(text),
                    float(confidence),
                )
            )
        return readings


def create_plate_reader(engine: str) -> FastAlprReader | HyperLPRReader:
    if engine == "fastalpr":
        return FastAlprReader()
    if engine == "hyperlpr3":
        return HyperLPRReader()
    raise ValueError(f"Unsupported plate-recognition engine: {engine}")
