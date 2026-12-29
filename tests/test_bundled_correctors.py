from pathlib import Path

import pytest

from layout_switcher.correctors.demo import DemoCorrector
from layout_switcher.correctors.onnx_runtime import OnnxQueryCorrector


def test_demo_corrector() -> None:
    assert DemoCorrector().process("зкщвгсешщт ьд") == "production ml"
    assert DemoCorrector().process("weather forecast") == "weather forecast"


@pytest.mark.skipif(
    not Path("models/LayoutSwapBERT_onnx/model.onnx").is_file(),
    reason="Optional ONNX checkpoint is not installed",
)
def test_bundled_onnx_corrector() -> None:
    assert OnnxQueryCorrector.from_bundled().process("зкщвгсешщт ьд") == "production ml"
