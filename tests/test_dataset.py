import random
import typing
from unittest.mock import Mock

import pytest
pytest.importorskip("torch")
from torch.utils.data._utils.worker import WorkerInfo

from layout_switcher import dataset, text_utils


LAYOUT_SWAP_CHANCE = 0.2
BUFFER_SIZE = 500
RANDOM_SEED = 42


def mock_worker_info(worker_id: int, num_workers: int) -> WorkerInfo:
    class MockWorkerInfo:
        def __init__(self, worker_id: int, num_workers: int) -> None:
            self.id = worker_id
            self.num_workers = num_workers

    return typing.cast("WorkerInfo", MockWorkerInfo(worker_id, num_workers))


def test_translated_dataset_init() -> None:
    data: typing.Final = ["Hello", "Привет"]
    tested_dataset: typing.Final = dataset.TranslatedDataset(
        data, tokenizer=Mock(), layout_swap_chance=LAYOUT_SWAP_CHANCE, buffer_size=BUFFER_SIZE, random_seed=RANDOM_SEED
    )
    assert tested_dataset.data == data
    assert tested_dataset.layout_swap_chance == LAYOUT_SWAP_CHANCE
    assert tested_dataset.buffer_size == BUFFER_SIZE
    assert tested_dataset.random.getstate() == random.Random(RANDOM_SEED).getstate()


def test_translated_dataset_iter_no_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    data: typing.Final = ["Hello", "Привет", "Test", "Другой"]
    expected_texts: typing.Final = ["MockedHello", "MockedPrivet", "MockedTest", "MockedDrugoy"]
    expected_masks: typing.Final = [[0] * 5, [1] * 6, [0] * 4, [1] * 6]

    expected_texts_iterator: typing.Final = iter(expected_texts)
    expected_masks_iterator: typing.Final = iter([[0] * 5, [1] * 6, [0] * 4, [1] * 6])

    def mock_swap_layout_randomly(*_: typing.Any, **__: typing.Any) -> tuple[str, str, list[int]]:
        text: typing.Final = next(expected_texts_iterator)
        return text, text, next(expected_masks_iterator)

    monkeypatch.setattr(text_utils, "swap_layout_randomly", mock_swap_layout_randomly)

    tested_dataset: typing.Final = iter(
        dataset.TranslatedDataset(data, tokenizer=Mock(), layout_swap_chance=0.5, buffer_size=2, random_seed=5)
    )

    collected_samples: typing.Final = []
    for _ in range(4):  # Collect 4 samples (all data items)
        sample = next(tested_dataset)
        collected_samples.append(sample)

    assert len(collected_samples) == len(expected_texts)
    for i, sample in enumerate(collected_samples):
        assert sample["text"] == expected_texts[i]
        assert sample["labels"] == expected_masks[i]
