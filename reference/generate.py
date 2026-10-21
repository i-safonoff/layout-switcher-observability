"""Regenerate the reference cohort from the pinned Russian search dataset."""

import polars as pl

from data.prepare import REFERENCE_OUTPUT, build_cohorts


def build_reference() -> pl.DataFrame:
    """Return the same reference rows shipped with the starter project."""
    return build_cohorts()[1]


if __name__ == "__main__":
    reference = build_reference()
    reference.write_parquet(REFERENCE_OUTPUT)
    print(f"Wrote {REFERENCE_OUTPUT}: {reference.height} rows")
