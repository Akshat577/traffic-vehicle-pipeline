from types import SimpleNamespace

import pytest

from pipeline.core import Box
from pipeline.recognizers import (
    FastAlprReader,
    HyperLPRReader,
    PlateRead,
    create_plate_reader,
    select_onnx_providers,
)


def test_fastalpr_adapter_converts_box_and_token_confidence():
    reader = object.__new__(FastAlprReader)
    box = SimpleNamespace(x1=1, y1=2, x2=30, y2=12)
    reader._model = SimpleNamespace(
        predict=lambda frame: [
            SimpleNamespace(
                detection=SimpleNamespace(bounding_box=box),
                ocr=SimpleNamespace(text="AB123", confidence=[0.8, 1.0]),
            )
        ]
    )

    assert reader.predict(object()) == [
        PlateRead(Box(1, 2, 30, 12), "AB123", 0.9)
    ]


def test_select_onnx_providers_prefers_cuda_and_avoids_coreml():
    assert select_onnx_providers(
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
    ) == (["CUDAExecutionProvider", "CPUExecutionProvider"], "cuda")
    assert select_onnx_providers(
        ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    ) == (["CPUExecutionProvider"], "cpu")
    assert select_onnx_providers(["CPUExecutionProvider"]) == (
        ["CPUExecutionProvider"],
        "cpu",
    )


def test_hyperlpr_adapter_converts_four_item_result():
    reader = object.__new__(HyperLPRReader)
    reader._model = lambda frame: [["测试123", 0.95, 0, [1, 2, 30, 12]]]

    assert reader.predict(object()) == [
        PlateRead(Box(1.0, 2.0, 30.0, 12.0), "测试123", 0.95)
    ]


def test_hyperlpr_rejects_malformed_results():
    reader = object.__new__(HyperLPRReader)
    reader._model = lambda frame: [["PLATE"]]

    with pytest.raises(ValueError, match="incomplete"):
        reader.predict(object())


def test_unknown_plate_engine_is_rejected():
    with pytest.raises(ValueError, match="Unsupported plate-recognition engine"):
        create_plate_reader("unknown")
