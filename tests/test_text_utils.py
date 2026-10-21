import random

import pytest

from layout_switcher import text_utils


LAYOUT_SWAP_CHANCE = 0.2
BUFFER_SIZE = 500
RANDOM_SEED = 42


@pytest.fixture
def random_generator() -> random.Random:
    return random.Random(RANDOM_SEED)


def test_split() -> None:
    assert text_utils.split("Звонит не клиент, которые,случайно ПЕРЕВЕЛ деньги") == [
        "Звонит",
        " ",
        "не",
        " ",
        "клиент",
        ",",
        " ",
        "которые",
        ",",
        "случайно",
        " ",
        "ПЕРЕВЕЛ",
        " ",
        "деньги",
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("hello", False),
        ("привет", True),
        ("hello привет", True),
        ("hello приве", True),
        ("hello прив", False),
        ("hello world привет", False),
    ],
)
def test_is_mostly_russian(text: str, expected: bool) -> None:
    assert text_utils.is_mostly_russian(text) is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("hello", "руддщ"),
        ("world", "цщкдв"),
        ("hello world", "руддщ цщкдв"),
        ("helloпривет", "руддщпривет"),
        ("helloмир", "руддщмир"),
        ("hello мир", "руддщ мир"),
        ("hello world привет", "руддщ цщкдв привет"),
        ("hello world мир", "руддщ цщкдв мир"),
    ],
)
def test_translate_en_ru(text: str, expected: str) -> None:
    assert text_utils.translate_en_ru(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("руддщ", "hello"),
        ("цщкдв", "world"),
        ("руддщ цщкдв", "hello world"),
        ("привет", "ghbdtn"),
        ("мир", "vbh"),
        ("руддщ мир", "hello vbh"),
        ("руддщ цщкдв привет", "hello world ghbdtn"),
        ("руддщ цщкдв мир", "hello world vbh"),
    ],
)
def test_translate_ru_en(text: str, expected: str) -> None:
    assert text_utils.translate_ru_en(text) == expected


@pytest.mark.parametrize(
    ("text", "expected_text", "expected_mask"),
    [
        ("hello", "hello", [0, 0, 0, 0, 0]),
        ("привет", "ghbdtn", [1, 1, 1, 1, 1, 1]),
        ("hello привет", "руддщ ghbdtn", [1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1]),
        ("hello, привет", "руддщ ghbdtn", [1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1]),
        ("hello мир", "hello мир", [0, 0, 0, 0, 0, 0, 0, 0, 0]),
        ("hello, мир", "hello мир", [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        ("hello world привет", "hello цщкдв привет", [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]),
    ],
)
def test_swap_layout_randomly(
    text: str, expected_text: str, expected_mask: list[int], random_generator: random.Random
) -> None:
    _, result_text, result_mask = text_utils.swap_layout_randomly(
        text, layout_swap_chance=0.3, random_generator=random_generator
    )
    assert len(result_text) == len(result_mask)
    assert result_text, result_mask == (expected_text, expected_mask)
