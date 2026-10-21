import random
import re
import string
import typing


RUSSIAN_LAYOUT = "йцукенгшщзхъфывапролджэячсмитьбюёЙЦУКЕНГШЩЗХЪФЫВАПРОЛДЖЭЯЧСМИТЬБЮЁ"
ENGLISH_LAYOUT = "qwertyuiop[]asdfghjkl;'zxcvbnm,.`QWERTYUIOP{}ASDFGHJKL:\"ZXCVBNM<>~"

RUSSIAN_LAYOUT_SET = set(RUSSIAN_LAYOUT)
ENGLISH_LAYOUT_SET = set(ENGLISH_LAYOUT)

EN_RU_TRANSLATION_TABLE = str.maketrans(ENGLISH_LAYOUT, RUSSIAN_LAYOUT)
RU_EN_TRANSLATION_TABLE = str.maketrans(RUSSIAN_LAYOUT, ENGLISH_LAYOUT)

RANDOM = random.Random(42)


def split(text: str) -> list:
    parts: typing.Final = re.split(r"(\s+)", text)
    result: typing.Final = []

    for part in parts:
        if part.strip() == "":  # it's a space or multiple spaces
            result.append(part)
        else:
            tokens = re.findall(r"\w+|[^\w\s]", part, re.UNICODE)
            result.extend(tokens)

    return result


def is_mostly_russian(text: str) -> bool:
    return sum(char in RUSSIAN_LAYOUT_SET for char in text) >= sum(char in ENGLISH_LAYOUT_SET for char in text)


def translate_en_ru(text: str) -> str:
    return text.translate(EN_RU_TRANSLATION_TABLE)


def translate_ru_en(text: str) -> str:
    return text.translate(RU_EN_TRANSLATION_TABLE)


def swap_layout_by_mask(text: str, mask: list[bool]) -> str:
    result: typing.Final = []
    for do_swap, char in zip(mask, text, strict=True):
        if do_swap:
            result.append(
                char.translate(EN_RU_TRANSLATION_TABLE)
                if char in ENGLISH_LAYOUT_SET
                else char.translate(RU_EN_TRANSLATION_TABLE)
            )
        else:
            result.append(char)

    return "".join(result)


def swap_layout_randomly(
    text: str,
    layout_swap_chance: float = 0.5,
    uppercase_chance: float = 0.3,
    random_generator: random.Random | None = None,
) -> tuple[str, str, list[int]]:
    if random_generator is None:
        random_generator = RANDOM

    result: typing.Final[list[str]] = []
    mask: typing.Final[list[int]] = []
    uppercased_result: typing.Final[list[str]] = []
    for one_token in split(text):
        if not one_token.strip(string.punctuation + " "):
            result.append(one_token)
            uppercased_result.append(one_token)
            mask.extend([0] * len(one_token))
            continue

        one_word = one_token.upper() if random_generator.random() < uppercase_chance else one_token
        uppercased_result.append(one_word)

        word_len = len(one_word)
        if not random_generator.random() < layout_swap_chance:
            result.append(one_word)
            mask.extend([0] * word_len)
        else:
            result.append(translate_ru_en(one_word) if is_mostly_russian(one_word) else translate_en_ru(one_word))
            mask.extend([1] * word_len)
    return "".join(uppercased_result), "".join(result), mask
