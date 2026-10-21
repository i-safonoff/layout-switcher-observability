# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "optimum-onnx[onnxruntime]>=0.1,<0.2",
#     "torch>=2,<3",
#     "transformers>=4.51,<5",
# ]
# ///

import argparse
import logging
import pathlib

from optimum.exporters.onnx import main_export


LOGGER = logging.getLogger(__name__)
TOKENIZER_FILE_NAME: str = "tokenizer_config.json"
PROJECT_DIR = pathlib.Path(__file__).resolve().parents[1]
TRAIN_OUTPUT_DIR = PROJECT_DIR / "outputs" / "LayoutSwapBERT"


def copy_tokenizer(model_path: pathlib.Path, output_dir: pathlib.Path) -> None:
    (output_dir / TOKENIZER_FILE_NAME).write_bytes((model_path / TOKENIZER_FILE_NAME).read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export Hugging Face model to ONNX format")
    parser.add_argument(
        "--model-path",
        type=str,
        default=TRAIN_OUTPUT_DIR / "final",
        help="Path to the trained Hugging Face model directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=TRAIN_OUTPUT_DIR.parent / f"{TRAIN_OUTPUT_DIR.name}_onnx",
        help="Directory to save the ONNX model",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="token-classification",
        help="Task type for the model",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    LOGGER.info(f"Converting model from {args.model_path} to ONNX: {args.output_dir}")
    main_export(model_name_or_path=args.model_path, output=args.output_dir, task=args.task, library_name="transformers")
    LOGGER.info(f"Copying tokenizer {TOKENIZER_FILE_NAME} from {args.model_path} to {args.output_dir}")
    copy_tokenizer(args.model_path, args.output_dir)
