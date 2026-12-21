"""Adapters for plate-recognition backends with different output APIs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pipeline.core import Box, confidence_value

DEFAULT_PLATE_DETECTOR_MODEL = "yolo-v9-t-384-license-plate-end2end"
DEFAULT_PLATE_OCR_MODEL = "cct-s-v2-global-model"


@dataclass(frozen=True)
class PlateRead:
    box: Box
    text: str
    confidence: float


def select_onnx_providers(
    available_providers: list[str] | tuple[str, ...],
    *,
    prefer_cuda: bool = True,
) -> tuple[list[str], str]:
    """Select ONNX Runtime providers and OCR device safely.

    Explicitly avoids CoreMLExecutionProvider because YOLOv9 end-to-end ONNX
    models with dynamic output shapes fail on zero-detection crops on macOS.
    """
    if prefer_cuda and "CUDAExecutionProvider" in available_providers:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"], "cuda"
    return ["CPUExecutionProvider"], "cpu"


def _resolve_runtime_providers(ocr_device: str) -> tuple[list[str], str]:
    try:
        import onnxruntime as ort

        available = ort.get_available_providers()
    except ImportError:
        available = ()
    if ocr_device == "cpu":
        return ["CPUExecutionProvider"], "cpu"
    if ocr_device == "cuda":
        return select_onnx_providers(available, prefer_cuda=True)
    if ocr_device == "auto":
        return select_onnx_providers(available, prefer_cuda=True)
    raise ValueError(f"Unsupported OCR device: {ocr_device}")


class FastAlprReader:
    def __init__(
        self,
        *,
        detector_model: str = DEFAULT_PLATE_DETECTOR_MODEL,
        ocr_model: str = DEFAULT_PLATE_OCR_MODEL,
        ocr_device: str = "auto",
    ) -> None:
        from fast_alpr import ALPR

        providers, resolved_ocr_device = _resolve_runtime_providers(ocr_device)
        self.detector_model = detector_model
        self.ocr_model = ocr_model
        self.providers = providers
        self.ocr_device = resolved_ocr_device
        self._model = ALPR(
            detector_model=detector_model,
            ocr_model=ocr_model,
            detector_providers=providers,
            ocr_providers=providers,
            ocr_device=resolved_ocr_device,
        )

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


def create_plate_reader(
    engine: str,
    *,
    detector_model: str = DEFAULT_PLATE_DETECTOR_MODEL,
    ocr_model: str = DEFAULT_PLATE_OCR_MODEL,
    ocr_device: str = "auto",
) -> FastAlprReader | HyperLPRReader:
    if engine == "fastalpr":
        return FastAlprReader(
            detector_model=detector_model,
            ocr_model=ocr_model,
            ocr_device=ocr_device,
        )
    if engine == "hyperlpr3":
        return HyperLPRReader()
    raise ValueError(f"Unsupported plate-recognition engine: {engine}")
