import pathlib
import typing

import pydantic


class Params(pydantic.BaseModel):
    data_file: str = "data/queries.parquet"
    val_save_file: str = "data/val.parquet"
    test_save_file: str = "data/test.parquet"
    train_save_file: str = "data/train.parquet"
    additional_train_path: str = "data/additional_train"
    val_size: float = 0.05
    test_size: float = 0.1
    max_seq_len: int = 512
    random_seed: int = 42

    @property
    def data_file_path(self) -> pathlib.Path:
        return pathlib.Path(self.data_file)

    @property
    def train_save_path(self) -> pathlib.Path:
        return pathlib.Path(self.train_save_file)

    @property
    def test_save_path(self) -> pathlib.Path:
        return pathlib.Path(self.test_save_file)

    @property
    def val_save_path(self) -> pathlib.Path:
        return pathlib.Path(self.val_save_file)


class TrainParams(pydantic.BaseModel):
    enable_early_stopping: bool = False
    layout_swap_chance: float = 0.5
    learning_rate: float = 8e-5
    batch_size: int = 512
    hidden_size: int = 192
    intermediate_size: int = 512
    num_hidden_layers: int = 6
    num_attention_heads: int = 3
    max_position_embeddings: int = 512
    max_steps: int = 50000
    eval_steps: int = 1000
    warmup_steps: int = 500
    eval_samples: int = 10000
    output_dir: pathlib.Path = pathlib.Path("outputs") / "LayoutSwapBERT"


class EvalParams(pydantic.BaseModel):
    test_real_size: int = 20000
    corrector: typing.Literal["BERT", "Tokenizer", "ONNX"] = "ONNX"


params = Params()
train_params = TrainParams()
eval_params = EvalParams()
