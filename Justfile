up:
    docker compose up --build -d

down:
    docker compose down

traffic:
    uv run locust -f layout_switcher/demo_traffic.py --headless --users 100 --spawn-rate 5 --run-time 60s --stop-timeout 10 --only-summary

install:
    uv sync --locked

train steps="1000" batch_size="16":
    uv run --locked --extra training python -m layout_switcher.split_data
    uv run --locked --extra training python -m layout_switcher.train --max-steps {{steps}} --batch-size {{batch_size}} --eval-samples 512 --eval-steps 200

test:
    uv run pytest

lint:
    uv run ruff check layout_switcher/api.py layout_switcher/repository.py layout_switcher/jobs data/prepare.py reference layout_switcher/demo_traffic.py layout_switcher/split_data.py layout_switcher/train.py layout_switcher/convert_onnx.py tests/test_homework_starter.py layout_switcher/correctors/onnx_runtime.py layout_switcher/correctors/tokenizer.py
    uv run ruff format --check layout_switcher/api.py layout_switcher/repository.py layout_switcher/jobs data/prepare.py reference layout_switcher/demo_traffic.py layout_switcher/split_data.py layout_switcher/train.py layout_switcher/convert_onnx.py tests/test_homework_starter.py layout_switcher/correctors/onnx_runtime.py layout_switcher/correctors/tokenizer.py
