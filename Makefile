.PHONY: setup data train causal anomaly bundle app test lint all refresh

setup:
	uv sync

data:
	uv run python -m src.pipeline

train:
	uv run python -m src.models.train
	uv run python -m src.models.risk
	uv run python -m src.app.bundle

causal:
	uv run python -m src.causal.did

bundle:
	uv run python -m src.app.bundle
	uv run python -m src.report_numbers

anomaly:
	uv run python -m src.anomaly.detect

app:
	uv run streamlit run src/app/streamlit_app.py

test:
	uv run pytest -m "not network"

lint:
	uv run ruff check . && uv run ruff format --check .

all: data train causal anomaly bundle

# Monthly refresh (run by .github/workflows/refresh.yml): new data, every model and report,
# the README's Key results section and the notebooks.
refresh: all
	uv run python -m src.readme_results
	uv run jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
