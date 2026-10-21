"""Daily Prefect starter: load yesterday's events and show one Polars statistic."""

from __future__ import annotations
import argparse
from datetime import UTC, date, datetime, time, timedelta

import polars as pl
import psycopg
from prefect import flow
from prefect.schedules import Cron

from layout_switcher.settings import Settings


REQUEST_SCHEMA = {
    "request_id": pl.String,
    "created_at": pl.Datetime(time_zone="UTC"),
    "source": pl.String,
    "input_text": pl.String,
    "corrected_text": pl.String,
    "was_corrected": pl.Boolean,
    "inference_ms": pl.Float64,
}
REJECTION_SCHEMA = {
    "request_id": pl.String,
    "rejected_at": pl.Datetime(time_zone="UTC"),
    "prediction_at": pl.Datetime(time_zone="UTC"),
    "source": pl.String,
}


def read_events(day: date, *, database_url: str | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Read a UTC cohort of predictions and all rejection feedback for that cohort."""
    start = datetime.combine(day, time.min, tzinfo=UTC)
    end = start + timedelta(days=1)
    dsn = database_url or Settings().database_url

    with psycopg.connect(dsn) as connection:
        requests = pl.read_database(
            """
            SELECT request_id::text AS request_id, created_at, source, input_text,
                   corrected_text, was_corrected, inference_ms
            FROM correction_requests
            WHERE created_at >= %s AND created_at < %s
            ORDER BY created_at, request_id
            """,
            connection=connection,
            execute_options={"params": (start, end)},
            schema_overrides=REQUEST_SCHEMA,
        )

        rejections = pl.read_database(
            """
            SELECT r.request_id::text AS request_id, r.rejected_at,
                   p.created_at AS prediction_at, p.source
            FROM correction_rejections AS r
            JOIN correction_requests AS p USING (request_id)
            WHERE p.created_at >= %s AND p.created_at < %s
            ORDER BY r.rejected_at, r.request_id
            """,
            connection=connection,
            execute_options={"params": (start, end)},
            schema_overrides=REJECTION_SCHEMA,
        )

    return requests, rejections


def mean_length_by_source(requests: pl.DataFrame) -> pl.DataFrame:
    """One worked example of a per-source statistic; add your own below."""
    return (
        requests.with_columns(pl.col("input_text").str.len_chars().alias("length_chars"))
        .group_by("source")
        .agg(
            pl.len().alias("sample_size"),
            pl.col("length_chars").mean().alias("mean_length_chars"),
        )
        .sort("source")
    )


@flow(name="daily-layout-switcher-monitoring")
def run_daily(day: date | None = None) -> None:
    """Process yesterday by default; an explicit date supports repeatable local runs."""
    selected_day = day or datetime.now(UTC).date() - timedelta(days=1)
    requests, rejections = read_events(selected_day)
    print(f"UTC day: {selected_day}; requests: {requests.height}; rejections: {rejections.height}")
    print(mean_length_by_source(requests))

    # STUDENT WORK:
    # 1. Calculate correction_rate and rejection_rate for the original request day.
    # 2. Load reference/queries.parquet and calculate the five required text features.
    # 3. Compare per-source feature distributions with Evidently and count drifted features.
    # 4. Upsert daily_feature_stats, including empty-day status.
    # 5. Publish feature drifts and their count to Pushgateway.


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or serve the daily monitoring flow")
    parser.add_argument("action", nargs="?", choices=["run", "serve"], default="run")
    parser.add_argument("--day", type=date.fromisoformat, help="UTC cohort date in YYYY-MM-DD format")
    args = parser.parse_args()
    if args.action == "serve":
        run_daily.serve(name="daily-layout-switcher-monitoring", schedules=[Cron("0 1 * * *", timezone="UTC")])
    else:
        run_daily(args.day)


if __name__ == "__main__":
    main()
