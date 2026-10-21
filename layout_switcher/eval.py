import json
import pathlib
import time
import typing

from tqdm.auto import tqdm

from layout_switcher.char_tokenizer import CharacterTokenizer
from layout_switcher.correctors.base import Corrector
from layout_switcher.params import eval_params, params, train_params


def eval_corrector(corrector: Corrector) -> tuple[float, list[tuple]]:
    total = 0
    correct = 0
    incorrect_items: typing.Final = []
    for item in tqdm(eval_dataset, total=eval_params.test_real_size):
        if item["text"] == item["original_text"]:
            continue

        total += 1
        if (corrected := corrector.process(item["text"])) == item["original_text"]:  # type: ignore[arg-type]
            correct += 1
        else:
            incorrect_items.append((item["original_text"], item["text"], corrected, item["labels"]))

    return correct / total, incorrect_items


if __name__ == "__main__":
    import polars as pl

    from layout_switcher.correctors.onnx_runtime import OnnxQueryCorrector
    from layout_switcher.correctors.tokenizer import TokenizerQueryCorrector
    from layout_switcher.correctors.transformer import TransformerQueryCorrector
    from layout_switcher.dataset import TranslatedDataset

    tokenizer = CharacterTokenizer.from_pretrained(train_params.output_dir / "final")
    eval_dataset = TranslatedDataset(
        pl.read_parquet(params.test_save_path)["query"].to_list(),
        tokenizer=tokenizer,
        max_samples=eval_params.test_real_size,
        random_seed=params.random_seed,
        include_original_text=True,
    )

    corrector: Corrector
    if eval_params.corrector == "BERT":
        corrector = TransformerQueryCorrector(train_params.output_dir / "final")
    elif eval_params.corrector == "ONNX":
        corrector = OnnxQueryCorrector(train_params.output_dir.parent / f"{train_params.output_dir.name}_onnx")
    elif eval_params.corrector == "Tokenizer":
        # Baseline
        corrector = TokenizerQueryCorrector.from_bundled()

    eval_start_time = time.perf_counter()
    accuracy, incorrect = eval_corrector(corrector)
    eval_time = time.perf_counter() - eval_start_time

    for original_text, corrupted_text, corrected_text, mask in incorrect:
        print("Original ", original_text)
        print("         ", "".join(["^" if x else " " for x in mask]))
        print("Corrupted", corrupted_text)
        print("Corrected", corrected_text)
        print("---")

    (pathlib.Path("outputs") / "metrics.json").write_text(json.dumps({"accuracy": accuracy, "eval_time": eval_time}))

    print("Accuracy", accuracy)
