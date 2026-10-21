FROM ghcr.io/astral-sh/uv:0.13.0 AS uv

FROM python:3.12-slim

COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY layout_switcher ./layout_switcher
COPY models ./models
COPY reference ./reference

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1

CMD ["uvicorn", "layout_switcher.api:app", "--host", "0.0.0.0", "--port", "8000"]
