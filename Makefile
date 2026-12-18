.PHONY: setup data train causal anomaly app test lint all

setup:
	uv sync

data:
	uv run python -m src.pipeline

train:
	uv run python -m src.models.train

causal:
	uv run python -m src.causal.did

anomaly:
	uv run python -m src.anomaly.detect

app:
	uv run streamlit run src/app/streamlit_app.py

test:
	uv run pytest -m "not network"

lint:
	uv run ruff check . && uv run ruff format --check .

all: data train causal anomaly
