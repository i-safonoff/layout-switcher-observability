from __future__ import annotations
import argparse
import pathlib
import typing

import onnxruntime as ort

from layout_switcher.char_tokenizer import CharacterTokenizer
from layout_switcher.correctors.base import ModelBasedCorrector


class OnnxQueryCorrector(ModelBasedCorrector):
    def __init__(self, model_path: str | pathlib.Path) -> None:
        self.model_path = pathlib.Path(model_path)
        self.tokenizer = CharacterTokenizer.from_pretrained(model_path)
        self.session = ort.InferenceSession(str(self.model_path / "model.onnx"), providers=["CPUExecutionProvider"])
        self.input_names = [one_input.name for one_input in self.session.get_inputs()]

    def mask(self, text: str) -> list[bool]:
        encoding: typing.Final = self.tokenizer([text], return_token_type_ids=False, return_tensors="np")
        input_data: typing.Final = {
            self.input_names[0]: encoding["input_ids"],
            self.input_names[1]: encoding["attention_mask"],
        }
        logits: typing.Final = self.session.run(output_names=["logits"], input_feed=input_data)[0]
        return (logits[0].argmax(-1)[0:-2] == 1).tolist()

    @classmethod
    def from_bundled(cls, model: str = "LayoutSwapBERT_onnx") -> OnnxQueryCorrector:
        model_path = pathlib.Path(__file__).resolve().parents[2] / "models" / model
        return cls(model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Layout Switcher CLI")
    parser.add_argument("text", type=str, help="Input text to correct")
    args = parser.parse_args()

    corrector = OnnxQueryCorrector.from_bundled()
    corrected_text = corrector.process(args.text)
    print(corrected_text)
