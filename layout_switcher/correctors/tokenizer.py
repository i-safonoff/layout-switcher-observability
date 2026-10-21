import enum
import logging
import pathlib
import re
import tarfile
import tempfile
import typing
import warnings

import numpy as np
from transformers import AutoTokenizer
from transformers.tokenization_utils import PreTrainedTokenizer

from layout_switcher.correctors.base import Corrector


LOGGER: typing.Final = logging.getLogger(__name__)


class TokenizerModel(enum.StrEnum):
    RUADAPT_QWEN = "ruadapt-qwen.tar.xz"


class TokenizerQueryCorrector(Corrector):
    """Tokenizer-based incorrect layout corrector.

    Change the layout of each word in a string to the correct one, based on the number of tokens.

    Args:
    ----
        * `min_chars_limit` — minimum number of characters to process.
        * `min_tokens_diff` — minimum significant difference in the number of tokens to change the layout.

    To identify the English layout of a string, we do not count occurrences of characters `.` and `,`

    """

    MIN_CHARS_LIMIT: typing.Final = 3
    MIN_TOKENS_DIFF: typing.Final = 1
    RUS_ALPH: typing.Final = "йцукенгшщзхъфывапролджэячсмитьбюёЙЦУКЕНГШЩЗХЪФЫВАПРОЛДЖЭЯЧСМИТЬБЮЁ"
    ENG_ALPH: typing.Final = "qwertyuiop[]asdfghjkl;'zxcvbnm,.`QWERTYUIOP{}ASDFGHJKL:\"ZXCVBNM<>~"
    ENG_ALPH_COUNT: typing.Final = "qwertyuiop[]asdfghjkl;'zxcvbnm`QWERTYUIOP{}ASDFGHJKL:\"ZXCVBNM<>~"

    def __init__(self, tokenizer_model: PreTrainedTokenizer | None = None) -> None:
        self.tokenizer_model: typing.Final = tokenizer_model
        self._rus_to_eng_translator: typing.Final[dict[int, int]] = str.maketrans(self.RUS_ALPH, self.ENG_ALPH)
        self._eng_to_rus_translator: typing.Final[dict[int, int]] = str.maketrans(self.ENG_ALPH, self.RUS_ALPH)
        self._rus_alphabet: typing.Final = set(self.RUS_ALPH)
        self._eng_count_alphabet: typing.Final = set(self.ENG_ALPH_COUNT)

    @classmethod
    def from_archive(
        cls,
        file_path: pathlib.Path,
        tokenizer_kwargs: dict[str, typing.Any] | None = None,
    ) -> typing.Self:
        with (
            warnings.catch_warnings(),
            tempfile.TemporaryDirectory() as temp_dir,
            tarfile.open(file_path) as tar_archive,
        ):
            tar_archive.extractall(temp_dir)  # noqa: S202
            warnings.simplefilter("ignore", category=FutureWarning)
            warnings.simplefilter("ignore", category=DeprecationWarning)
            tokenizer_model: typing.Final = AutoTokenizer.from_pretrained(
                temp_dir,
                **(tokenizer_kwargs or {}),
            )
        LOGGER.info(f"TransformersTokenizer initialized with tokenizer `{file_path}`")
        return cls(tokenizer_model)

    @classmethod
    def from_bundled(
        cls,
        model: TokenizerModel = TokenizerModel.RUADAPT_QWEN,
        tokenizer_kwargs: dict[str, typing.Any] | None = None,
    ) -> typing.Self:
        model_path = pathlib.Path(__file__).resolve().parents[2] / "models" / model
        return cls.from_archive(model_path, tokenizer_kwargs=tokenizer_kwargs)

    def process(self, text: str) -> str:
        return " ".join(self._get_best_layout(word) for word in text.split())

    def _tokenize(self, samples: list[str]) -> np.ndarray:
        if self.tokenizer_model is None:
            raise RuntimeError(
                "Tokenizer is not initialized, please provide `tokenizer_model` or load `from_bundled` model.",
            )
        return self.tokenizer_model(
            samples,
            return_tensors="np",
            return_attention_mask=False,
        )["input_ids"]

    def _get_best_layout(self, word: str) -> str:
        if len(word) <= self.MIN_CHARS_LIMIT:
            return word
        flipped_word: typing.Final = self._flip_layout(word)
        original_word_tokens_count: typing.Final = self._count_tokens(self._word_clear(word))
        flipped_word_tokens_count: typing.Final = self._count_tokens(self._word_clear(flipped_word))
        if (original_word_tokens_count - flipped_word_tokens_count) >= self.MIN_TOKENS_DIFF:
            return flipped_word
        return word

    def _flip_layout(self, word: str) -> str:
        rus_count: typing.Final = self._count_chars(word, self._rus_alphabet)
        eng_count: typing.Final = self._count_chars(word, self._eng_count_alphabet)
        if max(rus_count, eng_count) == 0:
            return word
        if rus_count > eng_count:
            return word.translate(self._rus_to_eng_translator)
        return word.translate(self._eng_to_rus_translator)

    def _count_chars(self, word: str, alphabet: set[str]) -> int:
        return sum(1 for char in word if char in alphabet)

    def _count_tokens(self, word: str) -> int:
        return self._tokenize([word]).shape[1]

    def _word_clear(self, word: str) -> str:
        return chain(word.lower(), remove_excess_spaces, remove_unwanted_characters, remove_numbers)


def remove_excess_spaces(text: str) -> str:
    return re.sub(r" +\n", r"\n", re.sub(r"(?: |\xa0)+", " ", text)).strip()


def remove_numbers(text: str) -> str:
    return re.sub(r"\d+", " ", text)


def remove_unwanted_characters(text: str) -> str:
    return re.sub(r"[^\w\s.₽$€£¥\n\'\[\];,.`\{\}:\"<>~]|[_]", " ", text)


def chain[T](argument: T, *functions: typing.Callable[[T], T]) -> T:
    processed_argument: T = argument
    for one_function in functions:
        processed_argument = one_function(processed_argument)
    return processed_argument
