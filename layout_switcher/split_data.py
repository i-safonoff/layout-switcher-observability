import argparse
import logging
import pathlib
import typing

import polars as pl

from layout_switcher.params import params


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def split_train_test_data(  # noqa: PLR0913, PLR0917
    data_file_path: pathlib.Path,
    train_save_path: pathlib.Path,
    val_save_path: pathlib.Path,
    test_save_path: pathlib.Path,
    val_size: float = 0.01,
    test_size: float = 0.05,
    random_seed: int = 42,
    max_seq_len: int = 512,
) -> None:
    logger.info(f"Reading dataset from {data_file_path}")
    dataset: typing.Final = (
        pl.read_parquet(data_file_path).unique("query").filter(pl.col("query").str.len_chars() <= max_seq_len)
    )
    logger.info(f"Dataset size after filtering: {len(dataset)}")

    logger.info(f"Sampling val dataset with val_size={val_size} and random_seed={random_seed}")
    val_dataset: typing.Final = dataset.sample(fraction=val_size, shuffle=True, seed=random_seed)
    logger.info(f"Val dataset size: {len(val_dataset)}")

    logger.info(f"Sampling test dataset with test_size={test_size} and random_seed={random_seed}")
    test_dataset: typing.Final = dataset.filter(pl.col("query").is_in(val_dataset["query"].to_list()).not_()).sample(
        fraction=test_size, shuffle=True, seed=random_seed
    )
    logger.info(f"Test dataset size: {len(test_dataset)}")

    logger.info("Creating train dataset")
    train_dataset: typing.Final = dataset.filter(
        pl.col("query").is_in(val_dataset["query"].to_list() + test_dataset["query"].to_list()).not_(),
    )
    logger.info(f"Train dataset size: {len(train_dataset)}")

    for save_path in (train_save_path, val_save_path, test_save_path):
        save_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving train dataset to {train_save_path}")
    train_dataset.write_parquet(train_save_path)
    logger.info(f"Saving val dataset to {val_save_path}")
    val_dataset.write_parquet(val_save_path)
    logger.info(f"Saving test dataset to {test_save_path}")
    test_dataset.write_parquet(test_save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split dataset into train and test sets.")
    parser.add_argument(
        "--data-file-path",
        type=pathlib.Path,
        default=params.data_file_path,
        help="Path to the input data file.",
    )
    parser.add_argument(
        "--train-save-path",
        type=pathlib.Path,
        default=params.train_save_path,
        help="Path to save the train dataset.",
    )
    parser.add_argument(
        "--val-save-path",
        type=pathlib.Path,
        default=params.val_save_path,
        help="Path to save the val dataset.",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=params.val_size,
        help="Fraction of the dataset to include in the val split.",
    )
    parser.add_argument(
        "--test-save-path",
        type=pathlib.Path,
        default=params.test_save_path,
        help="Path to save the test dataset.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=params.test_size,
        help="Fraction of the dataset to include in the test split.",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=params.max_seq_len,
        help="Maximum supported length of input.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=params.random_seed,
        help="Random seed for reproducibility.",
    )

    args = parser.parse_args()
    split_train_test_data(
        data_file_path=args.data_file_path,
        train_save_path=args.train_save_path,
        val_save_path=args.val_save_path,
        test_save_path=args.test_save_path,
        val_size=args.val_size,
        test_size=args.test_size,
        random_seed=args.random_seed,
        max_seq_len=args.max_seq_len,
    )
