import typing

from layout_switcher import text_utils


class Corrector(typing.Protocol):
    def process(self, text: str) -> str: ...


class ModelBasedCorrector(Corrector):
    def process(self, text: str) -> str:
        return text_utils.swap_layout_by_mask(text, mask=self.mask(text))

    def mask(self, text: str) -> list[bool]:
        raise NotImplementedError("Subclasses must implement this method")
