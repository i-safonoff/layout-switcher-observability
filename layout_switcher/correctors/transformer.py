import argparse
import pathlib
import typing

import torch
from transformers import ModernBertForTokenClassification

from layout_switcher import params
from layout_switcher.char_tokenizer import CharacterTokenizer
from layout_switcher.correctors.base import ModelBasedCorrector


class TransformerQueryCorrector(ModelBasedCorrector):
    def __init__(self, model_path: str | pathlib.Path) -> None:
        self.model_path = pathlib.Path(model_path)
        self.model = ModernBertForTokenClassification.from_pretrained(model_path)
        self.tokenizer = CharacterTokenizer.from_pretrained(model_path)

    def mask(self, text: str) -> list[bool]:
        encoding: typing.Final = self.tokenizer(text, return_tensors="pt", return_token_type_ids=False)
        with torch.inference_mode():
            logits: typing.Final = self.model.forward(**encoding).logits

        return torch.softmax(logits[0], 1)[0:-2, 1].detach().cpu().numpy().round().tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Layout Switcher CLI")
    parser.add_argument("text", type=str, help="Input text to correct")
    args = parser.parse_args()

    corrector = TransformerQueryCorrector(params.train_params.output_dir / "final")
    corrected_text = corrector.process(args.text)
    print(corrected_text)
