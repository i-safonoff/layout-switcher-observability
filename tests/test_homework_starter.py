"""Checks for the supplied parts of the monitoring homework."""

from __future__ import annotations
import uuid
from typing import TYPE_CHECKING

import polars as pl
from fastapi.testclient import TestClient

from data.prepare import DEMO_OUTPUT, REFERENCE_OUTPUT, SOURCES, TRAIN_OUTPUT, build_cohorts
from layout_switcher import api as api_module
from layout_switcher.jobs.daily import REQUEST_SCHEMA, mean_length_by_source
from layout_switcher.settings import Settings
from reference.generate import build_reference


if TYPE_CHECKING:
    import pytest


class FakeCorrector:
    def process(self, text: str) -> str:
        return "production ml" if text == "зкщвгсешщт ьд" else text


class FakeRepository:
    def __init__(self) -> None:
        self.rows: dict[uuid.UUID, tuple[str, str, str]] = {}
        self.rejections: set[uuid.UUID] = set()

    async def connect(self) -> None:
        return

    async def close(self) -> None:
        return

    async def check_connection(self) -> None:
        return

    async def save_correction(
        self,
        *,
        request_id: uuid.UUID,
        source: str,
        input_text: str,
        corrected_text: str,
        inference_ms: float,
    ) -> None:
        assert inference_ms >= 0
        self.rows[request_id] = (source, input_text, corrected_text)

    async def save_rejection(self, request_id: uuid.UUID) -> str | None:
        if request_id in self.rejections or request_id not in self.rows:
            return None
        self.rejections.add(request_id)
        return self.rows[request_id][0]


def test_api_contract_and_feedback() -> None:
    repository = FakeRepository()
    app = api_module.create_app(corrector=FakeCorrector(), repository=repository)
    with TestClient(app) as client:
        result = client.post("/correct", json={"text": "зкщвгсешщт ьд", "source": "web"})
        assert result.status_code == 200
        request_id = uuid.UUID(result.json()["request_id"])
        assert result.json()["corrected_text"] == "production ml"
        assert repository.rows[request_id] == ("web", "зкщвгсешщт ьд", "production ml")
        assert client.post("/rejections", json={"request_id": str(request_id)}).status_code == 204
        assert request_id in repository.rejections
        assert client.post("/rejections", json={"request_id": str(request_id)}).status_code == 204
        assert client.post("/rejections", json={"request_id": str(uuid.uuid4())}).status_code == 204

        unchanged = client.post("/correct", json={"text": "каталог", "source": "api"})
        assert client.post("/rejections", json={"request_id": unchanged.json()["request_id"]}).status_code == 204
        assert client.post("/correct", json={"text": "", "source": "web"}).status_code == 422
        assert client.post("/correct", json={"text": "тест", "source": "unknown"}).status_code == 422


def test_dataset_cohorts_are_reproducible_and_disjoint() -> None:
    train, reference, demo = build_cohorts()
    assert pl.read_parquet(TRAIN_OUTPUT).equals(train)
    assert pl.read_parquet(REFERENCE_OUTPUT).equals(reference)
    assert pl.read_parquet(DEMO_OUTPUT).equals(demo)
    assert reference.equals(build_reference())
    assert train.height == 7189
    assert reference.height == demo.height == 1096
    assert set(reference["source"]) == set(demo["source"]) == set(SOURCES)
    assert reference["text"].str.len_chars().max() <= 510
    assert demo["text"].str.len_chars().max() <= 510

    train_texts = {query.casefold() for query in train["query"]}
    reference_texts = {query.casefold() for query in reference["text"]}
    demo_texts = {query.casefold() for query in demo["text"]}
    demo_expected_texts = {query.casefold() for query in demo["expected_text"]}
    assert len(train_texts) == train.height
    assert len(reference_texts) == reference.height
    assert len(demo_texts) == demo.height
    assert train_texts.isdisjoint(reference_texts)
    assert train_texts.isdisjoint(demo_expected_texts)
    assert reference_texts.isdisjoint(demo_texts)
    assert 0 < demo.filter(pl.col("text") != pl.col("expected_text")).height < demo.height


def test_settings_read_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://example:example@localhost:5432/example")
    monkeypatch.setenv("HOMEWORK_API_URL", "http://localhost:19000")
    monkeypatch.setenv("PUSHGATEWAY_URL", "http://localhost:19091")

    settings = Settings()
    assert settings.database_url == "postgresql://example:example@localhost:5432/example"
    assert settings.homework_api_url == "http://localhost:19000"
    assert settings.pushgateway_url == "http://localhost:19091"


def test_mean_length_example() -> None:
    rows = pl.DataFrame(
        {
            "request_id": ["a", "b", "c"],
            "created_at": [None, None, None],
            "source": ["web", "web", "api"],
            "input_text": ["один", "два", "test"],
            "corrected_text": ["один", "два", "test"],
            "was_corrected": [False, False, False],
            "inference_ms": [1.0, 1.0, 1.0],
        },
        schema=REQUEST_SCHEMA,
    )
    result = mean_length_by_source(rows)
    assert result.filter(pl.col("source") == "web")["mean_length_chars"].item() == 3.5
    assert result.filter(pl.col("source") == "api")["sample_size"].item() == 1
