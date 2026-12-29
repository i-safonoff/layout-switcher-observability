# Layout Switcher Observability

Online metrics and daily data-drift reports for a keyboard-layout correction API. The service records corrections and user feedback, then compares query cohorts from web, mobile, and API traffic.

**Production ML lab · Central University**

![Grafana panels showing live correction and rejection rates and daily feature drift](docs/screenshots/drift-dashboard.jpg)

## How it works

```mermaid
flowchart LR
    Client["Search client / Locust"] --> API["FastAPI corrector"]
    API --> DB["PostgreSQL: requests and feedback"]
    API --> Prom["Prometheus"]
    DB --> Flow["Daily Prefect flow"]
    Ref["Synthetic reference cohort"] --> Flow
    Flow --> Drift["Polars + Evidently"]
    Drift --> DB
    Drift --> Push["Pushgateway"]
    Push --> Prom
    Prom --> Grafana["Grafana"]
```

- **Online telemetry.** Prometheus scrapes request, correction, and rejection counters partitioned by source. Rejection events are counted when new feedback is persisted.
- **Daily analysis.** Prefect processes a UTC day. Polars computes five query features. Evidently runs the Kolmogorov–Smirnov test against the reference cohort for each source.
- **Repeatable reports.** PostgreSQL upserts statistics by date, source, and metric. Feedback is associated with the date of the original request. The flow pushes drift p-values and counts to Prometheus through Pushgateway.

## Quickstart

Requires Docker Compose for the service and Python 3.12 with [uv](https://docs.astral.sh/uv/) for the traffic generator and tests.

```bash
docker compose up --build -d
curl -fsS http://127.0.0.1:18000/correct \
  -H 'Content-Type: application/json' \
  -d '{"source":"web","text":"зкщвгсешщт ьд"}'
```

The example types the English phrase `production ml` on a Russian keyboard. The default word-list corrector makes the monitoring demo reproducible with the files in this repository. For ONNX Runtime inference, mount a trained checkpoint under `models/` and set `ONNX_MODEL_PATH=/app/models/LayoutSwapBERT_onnx` before starting Compose. The optional training and export entry points are `layout_switcher.train` and `layout_switcher.convert_onnx`.

```bash
uv sync --locked
uv run locust -f layout_switcher/demo_traffic.py --headless -u 3 -r 1 -t 45s
docker compose exec prefect-worker python -m layout_switcher.jobs.daily run --day "$(date -u +%F)"
```

| Service | Local URL |
| --- | --- |
| API / Swagger | http://127.0.0.1:18000/docs |
| Grafana | http://127.0.0.1:3000 |
| Prometheus | http://127.0.0.1:9090 |
| Prefect | http://127.0.0.1:4200 |

Grafana uses `admin` / `admin` for the local demo. The stack stores submitted query text. Use synthetic traffic when demonstrating it.

The live demo processed **90 correction requests and 13 rejections** across three sources. The daily flow completed and published 15 feature/source drift series.

## Repository layout

| Path | Purpose |
| --- | --- |
| `layout_switcher/api.py` | Correction API, feedback endpoint, and request instrumentation |
| `layout_switcher/jobs/daily.py` | Daily aggregation, drift tests, persistence, and publishing |
| `layout_switcher/correctors/` | Local demo and ONNX Runtime inference |
| `infra/` | PostgreSQL, Prometheus, and provisioned Grafana dashboard |
| `data/`, `reference/` | Versioned synthetic data, generation, and reference cohorts |
| `tests/` | API, correction, and data preparation tests |

```bash
uv run --locked pytest
```

## Credits

The service scaffold comes from Central University's Production ML course. The synthetic search queries are from EmbeddingStudio, distributed under Apache 2.0. [Data provenance and license](data/source/SOURCE.md)
