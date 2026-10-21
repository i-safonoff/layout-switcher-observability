import random
import typing

import torch
from torch.utils.data import IterableDataset
from torch.utils.data._utils.worker import WorkerInfo
from transformers.tokenization_utils import PreTrainedTokenizer

from layout_switcher import text_utils


def split_data_for_worker(data: list[str], worker_info: WorkerInfo | None) -> tuple[int, int]:
    if worker_info is None:
        # single-process data loading, return the full range
        return 0, len(data)
    # in a worker process: split workload
    per_worker: typing.Final = len(data) // worker_info.num_workers
    worker_id: typing.Final = worker_info.id
    iter_start: typing.Final = worker_id * per_worker
    iter_end = iter_start + per_worker
    # Handle the last worker to include any remaining data
    if worker_id == worker_info.num_workers - 1:
        iter_end = len(data)
    return iter_start, iter_end


class TranslatedDataset(IterableDataset):
    def __init__(  # noqa: PLR0913, PLR0917
        self,
        data: list[str],
        tokenizer: PreTrainedTokenizer,
        layout_swap_chance: float = 0.5,
        uppercase_chance: float = 0.3,
        buffer_size: int = 1000,
        random_seed: int | None = 42,
        max_samples: int | None = None,
        include_original_text: bool = False,
    ) -> None:
        self.data: list[str] = data
        self.tokenizer: PreTrainedTokenizer = tokenizer
        self.layout_swap_chance: float = layout_swap_chance
        self.uppercase_chance: float = uppercase_chance
        self.buffer_size: int = buffer_size
        self.max_samples: int | None = max_samples
        self.random: random.Random = random.Random(random_seed)
        self.include_original_text: bool = include_original_text

    def __iter__(self) -> typing.Generator[dict[str, str | list[int]], None, None]:
        for sample_num, sample in enumerate(self._iter_infinitely()):
            if self.max_samples and sample_num >= self.max_samples:
                break
            yield sample

    def _yield_from_buffer(self, buffer: list[tuple[str, str, list[int]]]) -> typing.Generator[dict, None, None]:
        self.random.shuffle(buffer)
        for original_text, text, labels in buffer:
            result = {"text": text, "labels": labels, "input_ids": self.tokenizer.encode(text)}
            if self.include_original_text:
                result["original_text"] = original_text
            yield result

    def _iter_infinitely(self) -> typing.Generator[dict[str, str | list[int]], None, None]:
        buffer: list[tuple] = []
        while True:
            for idx in range(*split_data_for_worker(self.data, torch.utils.data.get_worker_info())):
                buffer.append(
                    text_utils.swap_layout_randomly(
                        self.data[idx],
                        layout_swap_chance=self.layout_swap_chance,
                        uppercase_chance=self.uppercase_chance,
                        random_generator=self.random,
                    )
                )
                if len(buffer) >= self.buffer_size:
                    yield from self._yield_from_buffer(buffer)
                    buffer = []
            if buffer:
                yield from self._yield_from_buffer(buffer)
