# Search-query source

The source is EmbeddingStudio's [Synthetic Search Queries: Russian](https://huggingface.co/datasets/EmbeddingStudio/synthetic-search-queries-ru), pinned to [revision `6787ef95`](https://huggingface.co/datasets/EmbeddingStudio/synthetic-search-queries-ru/tree/6787ef95abfd07a3777872419b15aa533cdda650). The dataset is distributed under [Apache License 2.0](LICENSE-2.0.txt).

| File | SHA-256 |
| --- | --- |
| `train-00000-of-00001.parquet` | `945eedb471550e0df30a8e3ec7ca4cca2cecc3802101962b451c3fe3a1d2ce1e` |
| `test-00000-of-00001.parquet` | `21ff79de51251fe6fa9f5f10b06f8d2bd1d0cf28280e04fb99c2d7e68ce92c64` |

The queries were generated with GPT-4 Turbo. Run `uv run python -m data.prepare` to recreate the training, reference, and demo traffic cohorts. Preparation normalizes Unicode, removes duplicates, separates cohorts with a deterministic hash, and injects keyboard-layout swaps into some examples.
