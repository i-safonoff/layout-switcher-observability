from layout_switcher.correctors.onnx_runtime import OnnxQueryCorrector


def test_bundled_onnx_corrector() -> None:
    assert OnnxQueryCorrector.from_bundled().process("зкщвгсешщт ьд") == "production ml"
