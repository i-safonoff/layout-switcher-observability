"""Locust scenario that produces corrections and rejection feedback."""

from http import HTTPStatus

import polars as pl
from locust import HttpUser, between, task

from data.prepare import DEMO_OUTPUT
from layout_switcher.settings import Settings


DEMO_QUERIES = (
    ("web", "зкщвгсешщт ьд", "production ml"),
    ("mobile", "сщаауу", "coffee"),
    ("api", "цуферук", "weather"),
    ("web", "зкщвгсешщт ьд", "зкщвгсешщт ьд"),
    ("mobile", "weather forecast", "weather forecast"),
    ("api", "station departures", "station departures"),
)
QUERIES = DEMO_QUERIES + tuple(
    pl.read_parquet(DEMO_OUTPUT, columns=["source", "text", "expected_text"]).iter_rows()
)


class SearchUser(HttpUser):
    """Cycle through held-out queries and reject some proposed corrections."""

    host = Settings().homework_api_url
    wait_time = between(0.2, 0.5)

    def on_start(self) -> None:
        self.query_index = 0

    @task
    def search(self) -> None:
        index = self.query_index
        self.query_index += 1
        source, text, expected_text = QUERIES[index % len(QUERIES)]

        with self.client.post("/correct", json={"source": source, "text": text}, catch_response=True) as response:
            if response.status_code != HTTPStatus.OK:
                response.failure(f"Correction returned HTTP {response.status_code}")
                return
            try:
                result = response.json()
                corrected_text = result["corrected_text"]
                request_id = result["request_id"]
            except (ValueError, KeyError, TypeError):
                response.failure("Correction response has no text or request ID")
                return

        if corrected_text not in (text, expected_text):
            self.client.post("/rejections", json={"request_id": request_id})
