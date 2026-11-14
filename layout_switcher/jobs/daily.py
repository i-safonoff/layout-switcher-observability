"""Daily Prefect starter: load yesterday's events and show one Polars statistic."""

from __future__ import annotations
import argparse
import re
import string
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import polars as pl
import psycopg
from evidently import Report
from evidently.presets import DataDriftPreset
from prefect import flow
from prefect.schedules import Cron
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

from layout_switcher.settings import Settings


SOURCES = ("web", "mobile", "api")
DRIFT_THRESHOLD = 0.05
REFERENCE_PATH = Path(__file__).resolve().parents[2] / "reference" / "queries.parquet"
PUNCTUATION = f"[{re.escape(string.punctuation)}\\p{{P}}]"


def share_of(pattern: str) -> pl.Expr:
    length = pl.col("text").str.len_chars()
    return pl.when(length == 0).then(0.0).otherwise(pl.col("text").str.count_matches(pattern) / length)


FEATURE_EXPRESSIONS = {
    "query_length_chars": pl.col("text").str.len_chars().cast(pl.Float64),
    "word_count": pl.col("text").str.extract_all(r"\S+").list.len().cast(pl.Float64),
    "latin_fraction": share_of("[A-Za-z]"),
    "digit_fraction": share_of(r"\d"),
    "punctuation_fraction": share_of(PUNCTUATION),
}
FEATURES = tuple(FEATURE_EXPRESSIONS)

UPSERT_STATS = """
INSERT INTO daily_feature_stats
    (day, source, metric_name, current_value, reference_value, drift_value, sample_size, status)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (day, source, metric_name) DO UPDATE SET
    current_value = EXCLUDED.current_value,
    reference_value = EXCLUDED.reference_value,
    drift_value = EXCLUDED.drift_value,
    sample_size = EXCLUDED.sample_size,
    status = EXCLUDED.status,
    calculated_at = now()
"""


@dataclass(frozen=True)
class StatRow:
    day: date
    source: str
    metric_name: str
    sample_size: int
    current_value: float | None = None
    reference_value: float | None = None
    drift_value: float | None = None

    @property
    def status(self) -> str:
        return "ok" if self.current_value is not None else "insufficient_data"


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


def text_features(texts: pl.Series) -> pl.DataFrame:
    return texts.alias("text").to_frame().select(**FEATURE_EXPRESSIONS)


def load_reference() -> dict[str, pl.DataFrame]:
    reference = pl.read_parquet(REFERENCE_PATH)
    return {source: text_features(reference.filter(pl.col("source") == source)["text"]) for source in SOURCES}


def business_rates(requests: pl.DataFrame, rejections: pl.DataFrame) -> tuple[float, float | None]:
    corrected = requests.filter(pl.col("was_corrected"))
    rejected = corrected.join(rejections, on="request_id", how="semi")
    rejection_rate = rejected.height / corrected.height if corrected.height else None
    return corrected.height / requests.height, rejection_rate


def feature_drift(current: pl.DataFrame, reference: pl.DataFrame) -> dict[str, float]:
    report = Report([DataDriftPreset(columns=list(FEATURES), method="ks", threshold=DRIFT_THRESHOLD)])
    snapshot = report.run(current_data=current.to_pandas(), reference_data=reference.to_pandas())
    return {
        metric["config"]["column"]: float(metric["value"])
        for metric in snapshot.dict()["metrics"]
        if metric["config"]["type"] == "evidently:metric_v2:ValueDrift"
    }


def source_stats(
    day: date,
    source: str,
    requests: pl.DataFrame,
    rejections: pl.DataFrame,
    reference: pl.DataFrame,
) -> list[StatRow]:
    size = requests.height
    reference_means = {name: reference[name].mean() for name in FEATURES}
    if size == 0:
        names = ("correction_rate", "rejection_rate", *FEATURES, "drifted_feature_count")
        return [StatRow(day, source, name, 0, reference_value=reference_means.get(name)) for name in names]

    correction_rate, rejection_rate = business_rates(requests, rejections)
    current = text_features(requests["input_text"])
    p_values = feature_drift(current, reference)
    drifted = sum(p_value < DRIFT_THRESHOLD for p_value in p_values.values())
    return [
        StatRow(day, source, "correction_rate", size, correction_rate),
        StatRow(day, source, "rejection_rate", size, rejection_rate),
        *(
            StatRow(day, source, name, size, current[name].mean(), reference_means[name], p_values[name])
            for name in FEATURES
        ),
        StatRow(day, source, "drifted_feature_count", size, float(drifted)),
    ]


def calculate_stats(day: date, requests: pl.DataFrame, rejections: pl.DataFrame) -> list[StatRow]:
    reference = load_reference()
    return [
        row
        for source in SOURCES
        for row in source_stats(
            day,
            source,
            requests.filter(pl.col("source") == source),
            rejections.filter(pl.col("source") == source),
            reference[source],
        )
    ]


def save_stats(rows: list[StatRow], *, database_url: str | None = None) -> None:
    parameters = [
        (
            row.day,
            row.source,
            row.metric_name,
            row.current_value,
            row.reference_value,
            row.drift_value,
            row.sample_size,
            row.status,
        )
        for row in rows
    ]
    with psycopg.connect(database_url or Settings().database_url) as connection, connection.cursor() as cursor:
        cursor.executemany(UPSERT_STATS, parameters)


def publish_stats(rows: list[StatRow]) -> None:
    registry = CollectorRegistry()
    feature_drift_gauge = Gauge(
        "layout_switcher_feature_drift",
        "KS p-value of a feature against the reference",
        ["source", "feature"],
        registry=registry,
    )
    drifted_features_gauge = Gauge(
        "layout_switcher_drifted_features", "Number of drifted features", ["source"], registry=registry
    )
    for row in rows:
        if row.metric_name in FEATURES and row.drift_value is not None:
            feature_drift_gauge.labels(source=row.source, feature=row.metric_name).set(row.drift_value)
        elif row.metric_name == "drifted_feature_count" and row.current_value is not None:
            drifted_features_gauge.labels(source=row.source).set(row.current_value)
    push_to_gateway(Settings().pushgateway_url, job="layout_switcher_daily", registry=registry)


@flow(name="daily-layout-switcher-monitoring")
def run_daily(day: date | None = None) -> None:
    """Process yesterday by default; an explicit date supports repeatable local runs."""
    selected_day = day or datetime.now(UTC).date() - timedelta(days=1)
    requests, rejections = read_events(selected_day)
    print(f"UTC day: {selected_day}; requests: {requests.height}; rejections: {rejections.height}")
    print(mean_length_by_source(requests))

    stats = calculate_stats(selected_day, requests, rejections)
    save_stats(stats)
    publish_stats(stats)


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
