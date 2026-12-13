PY ?= python
SPLITS ?= train dev test
N ?= 500

install:
	pip install -r requirements.txt -r requirements-ui.txt

test:
	$(PY) -m pytest -q

# offline smoke test of the whole pipeline (no downloads, no API keys)
toy:
	$(PY) -m qasper_rag --toy build-index
	$(PY) -m qasper_rag --toy eval-retrieval
	$(PY) -m qasper_rag --toy eval-e2e --n 0 --judge
	$(PY) -m qasper_rag --toy report

data:
	$(PY) -m qasper_rag download

index:
	$(PY) -m qasper_rag build-index --splits $(SPLITS)

retrieval:
	$(PY) -m qasper_rag eval-retrieval --splits $(SPLITS) --eval-split dev --scope paper
	$(PY) -m qasper_rag eval-retrieval --splits $(SPLITS) --eval-split dev --scope corpus

e2e:
	$(PY) -m qasper_rag eval-e2e --splits $(SPLITS) --eval-split dev --n $(N) --judge

report:
	$(PY) -m qasper_rag report --update-readme

api:
	uvicorn qasper_rag.api:app --host 0.0.0.0 --port 8000

app:
	streamlit run app.py

.PHONY: install test toy data index retrieval e2e report api app
