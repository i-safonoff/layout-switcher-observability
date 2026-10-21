# mypy: disable-error-code="attr-defined"

import argparse
import logging
import pathlib
import sys
import typing

import polars as pl
import torch
from transformers import (
    DataCollatorForTokenClassification,
    ModernBertConfig,
    ModernBertForTokenClassification,
    Trainer,
    TrainingArguments,
)
from transformers.trainer_callback import EarlyStoppingCallback

from layout_switcher import dataset, text_utils
from layout_switcher.char_tokenizer import CharacterTokenizer
from layout_switcher.params import TrainParams, params, train_params


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

IS_ARM = sys.platform == "darwin"


def train_model(
    train_save_path: pathlib.Path,
    val_save_path: pathlib.Path,
    output_dir: pathlib.Path,
    additional_train_path: pathlib.Path,
    run_params: TrainParams,
) -> None:
    logger.info("Initializing tokenizer...")
    tokenizer: typing.Final = CharacterTokenizer(
        text_utils.RUSSIAN_LAYOUT + text_utils.ENGLISH_LAYOUT + " ",
        model_max_length=run_params.max_position_embeddings,
    )
    collator: typing.Final = DataCollatorForTokenClassification(tokenizer=tokenizer)

    logger.info("Loading datasets...")
    train_dataset: typing.Final = dataset.TranslatedDataset(
        pl.read_parquet(train_save_path, columns=["query"])["query"].to_list(),
        tokenizer=tokenizer,
        random_seed=params.random_seed,
        layout_swap_chance=run_params.layout_swap_chance,
    )
    if additional_train_path.exists() and any(additional_train_path.glob("*.parquet")):
        logger.info(
            f"Found data to add to training in {additional_train_path}: {list(additional_train_path.glob('*.parquet'))}"
        )
        train_dataset.data.extend(pl.read_parquet(additional_train_path, columns=["query"])["query"].to_list())
        train_dataset.data = list(set(train_dataset.data))

    logger.info(f"Train dataset size: {len(train_dataset.data)}")

    val_dataset: typing.Final = dataset.TranslatedDataset(
        pl.read_parquet(val_save_path)["query"].to_list(),
        tokenizer=tokenizer,
        max_samples=run_params.eval_samples,
        random_seed=params.random_seed,
    )

    logger.info("Configuring model...")
    config: typing.Final = ModernBertConfig(
        vocab_size=tokenizer.vocab_size,
        num_labels=2,
        hidden_size=run_params.hidden_size,
        intermediate_size=run_params.intermediate_size,
        num_hidden_layers=run_params.num_hidden_layers,
        num_attention_heads=run_params.num_attention_heads,
        max_position_embeddings=run_params.max_position_embeddings,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        cls_token_id=tokenizer.cls_token_id,
        sep_token_id=tokenizer.sep_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    logger.info("Setting up training arguments...")
    training_args: typing.Final = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=run_params.learning_rate,
        per_device_train_batch_size=run_params.batch_size,
        per_device_eval_batch_size=run_params.batch_size,
        max_grad_norm=0.5,
        max_steps=100000 if run_params.enable_early_stopping else run_params.max_steps,
        warmup_steps=run_params.warmup_steps,
        num_train_epochs=1,
        lr_scheduler_type="linear",
        optim="adamw_torch",
        adam_beta1=0.9,
        adam_beta2=0.98,
        adam_epsilon=1e-6,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        logging_strategy="steps",
        logging_steps=100,
        eval_strategy="steps",
        eval_steps=run_params.eval_steps,
        eval_on_start=True,
        save_strategy="steps",
        save_steps=run_params.eval_steps,
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        push_to_hub=False,
        torch_empty_cache_steps=100,
        dataloader_pin_memory=not IS_ARM,
    )

    logger.info("Initializing model...")
    model: typing.Final = ModernBertForTokenClassification(config=config)

    model_params_count: typing.Final[int] = model.num_parameters()
    logger.info(f"Model params count: {model_params_count}")

    logger.info("Setting up trainer...")
    trainer: typing.Final = Trainer(
        model=model,
        args=training_args,
        data_collator=collator,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
    )

    if run_params.enable_early_stopping:
        trainer.add_callback(EarlyStoppingCallback(early_stopping_patience=3))

    logger.info("Starting training...")
    trainer.train()
    trainer.save_model(output_dir / "final")


def main() -> None:
    parser: typing.Final = argparse.ArgumentParser(description="Train a ModernBertForTokenClassification model.")
    parser.add_argument(
        "--train_save_path", type=pathlib.Path, default=params.train_save_path, help="Path to the training dataset."
    )
    parser.add_argument(
        "--val_save_path", type=pathlib.Path, default=params.val_save_path, help="Path to the val dataset."
    )
    parser.add_argument(
        "--output_dir",
        type=pathlib.Path,
        default=train_params.output_dir,
        help="Output directory for the model.",
    )
    parser.add_argument(
        "--additional-train-path",
        type=pathlib.Path,
        default=params.additional_train_path,
        help="Data to add to train.",
    )
    parser.add_argument("--max-steps", type=int, default=train_params.max_steps, help="Number of training steps.")
    parser.add_argument("--batch-size", type=int, default=train_params.batch_size, help="Per-device batch size.")
    parser.add_argument("--eval-samples", type=int, default=train_params.eval_samples, help="Validation sample count.")
    parser.add_argument("--eval-steps", type=int, default=train_params.eval_steps, help="Validation interval in steps.")

    args: typing.Final = parser.parse_args()
    run_params = train_params.model_copy(
        update={
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "eval_samples": args.eval_samples,
            "eval_steps": args.eval_steps,
        }
    )

    train_model(args.train_save_path, args.val_save_path, args.output_dir, args.additional_train_path, run_params)


if __name__ == "__main__":
    main()
