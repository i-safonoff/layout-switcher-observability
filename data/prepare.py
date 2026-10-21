"""Build disjoint train, reference, and demo cohorts from the bundled dataset."""

import hashlib
import re
import unicodedata
from pathlib import Path

import polars as pl

from layout_switcher.text_utils import translate_ru_en


DATA_DIR = Path(__file__).resolve().parent
PROJECT_DIR = DATA_DIR.parent
TRAIN_SOURCE = DATA_DIR / "source" / "train-00000-of-00001.parquet"
TEST_SOURCE = DATA_DIR / "source" / "test-00000-of-00001.parquet"
TRAIN_OUTPUT = DATA_DIR / "queries.parquet"
REFERENCE_OUTPUT = PROJECT_DIR / "reference" / "queries.parquet"
DEMO_OUTPUT = DATA_DIR / "demo_traffic.parquet"
SOURCES = ("web", "mobile", "api")
RUSSIAN_WORD = re.compile(r"[А-Яа-яЁё]{4,}")
MAX_QUERY_LENGTH = 510
LAYOUT_SWAP_MODULUS = 5
LAYOUT_SWAP_THRESHOLD = 2


def _hash_number(kind: str, query: str) -> int:
    digest = hashlib.sha256(f"{kind}\0{query}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _unique_queries(path: Path, *, exclude: set[str] | None = None) -> list[str]:
    seen = set() if exclude is None else set(exclude)
    result = []
    for raw_query in pl.read_parquet(path, columns=["Query"])["Query"]:
        if raw_query is None:
            continue
        query = unicodedata.normalize("NFKC", raw_query).strip()
        key = query.casefold()
        if not query or len(query) > MAX_QUERY_LENGTH or not RUSSIAN_WORD.search(query) or key in seen:
            continue
        seen.add(key)
        result.append(query)
    return result


def _swap_first_russian_word(query: str) -> str:
    word = RUSSIAN_WORD.search(query)
    if word is None:
        return query
    return f"{query[: word.start()]}{translate_ru_en(word.group())}{query[word.end() :]}"


def _as_events(queries: list[str], *, include_expected_text: bool = False) -> pl.DataFrame:
    rows = []
    for query in queries:
        source = SOURCES[_hash_number("source", query) % len(SOURCES)]
        should_swap_layout = _hash_number("layout", query) % LAYOUT_SWAP_MODULUS < LAYOUT_SWAP_THRESHOLD
        text = _swap_first_russian_word(query) if should_swap_layout else query
        row = {"source": source, "text": text}
        if include_expected_text:
            row["expected_text"] = query
        rows.append(row)
    schema = {"source": pl.String, "text": pl.String}
    if include_expected_text:
        schema["expected_text"] = pl.String
    return pl.DataFrame(rows, schema=schema)


def build_cohorts() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Return clean training queries and two disjoint traffic cohorts."""
    train_queries = _unique_queries(TRAIN_SOURCE)
    test_queries = _unique_queries(TEST_SOURCE, exclude={query.casefold() for query in train_queries})
    test_queries.sort(key=lambda query: (_hash_number("split", query), query))
    midpoint = len(test_queries) // 2
    return (
        pl.DataFrame({"query": train_queries}),
        _as_events(test_queries[:midpoint]),
        _as_events(test_queries[midpoint:], include_expected_text=True),
    )


def main() -> None:
    """Regenerate the three committed Parquet files from the pinned source."""
    train, reference, demo = build_cohorts()
    for path, frame in ((TRAIN_OUTPUT, train), (REFERENCE_OUTPUT, reference), (DEMO_OUTPUT, demo)):
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(path)
        print(f"Wrote {path}: {frame.height} rows")


if __name__ == "__main__":
    main()
