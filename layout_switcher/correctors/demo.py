"""A small word-list corrector for local monitoring demos."""

import re
from typing import ClassVar

from layout_switcher.text_utils import translate_ru_en


class DemoCorrector:
    """Recognize known English words typed on a Russian keyboard."""

    WORDS: ClassVar[frozenset[str]] = frozenset({
        "airport", "coffee", "delivery", "hotel", "ml", "monitoring",
        "production", "search", "station", "weather",
    })

    def process(self, text: str) -> str:
        def correct_word(match: re.Match[str]) -> str:
            original = match.group()
            translated = translate_ru_en(original)
            return translated if translated.lower() in self.WORDS else original

        return re.sub(r"[а-яё]+", correct_word, text, flags=re.IGNORECASE)
