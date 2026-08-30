# Fraud Risk Manager — one-command reproducibility.
#   make setup && make all && make serve

PY ?= python

.PHONY: help setup data train verifier explain pipeline evaluate all test \
        serve dashboard clean real-data

help:
	@echo "setup      install Python dependencies"
	@echo "data       generate the synthetic IEEE-CIS-shaped dataset"
	@echo "all        data -> detector -> verifier -> explain -> pipeline -> evaluate"
	@echo "test       run the unit test suite"
	@echo "serve      start the FastAPI service on :8000"
	@echo "dashboard  start the Next.js dashboard on :3000"
	@echo "real-data  instructions for swapping in the real Kaggle dataset"
	@echo "clean      remove generated models and outputs"

setup:
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) data/generate_synthetic_data.py

train:
	$(PY) -m src.train_detector --leakage-demo

verifier:
	$(PY) -m src.verifier

explain:
	$(PY) -m src.explain

pipeline:
	$(PY) -m src.pipeline

evaluate:
	$(PY) -m src.evaluate

# The documented run order. Each step self-checks before the next relies on it.
all: data train verifier explain pipeline evaluate
	@echo ""
	@echo "Done. Charts and evaluation_summary.json are in outputs/."

test:
	$(PY) run_tests.py

serve:
	$(PY) -m uvicorn api:app --port 8000 --reload

dashboard:
	cd dashboard && npm install && npm run dev

real-data:
	@echo "1. Accept the competition rules (click 'Late Submission'):"
	@echo "   https://www.kaggle.com/c/ieee-fraud-detection/rules"
	@echo "2. kaggle competitions download -c ieee-fraud-detection -f train_transaction.csv -p data/ieee"
	@echo "   kaggle competitions download -c ieee-fraud-detection -f train_identity.csv  -p data/ieee"
	@echo "   (unzip both into data/ieee/)"
	@echo "3. In src/config.py set:"
	@echo "     DATA_DIR      = os.path.join(ROOT, 'data', 'ieee')"
	@echo "     AMOUNT_TO_INR = 85.0     # IEEE-CIS amounts are USD"
	@echo "4. make all"

clean:
	rm -rf models/*.joblib models/*.json models/*.csv outputs/*.png outputs/*.json \
	       outputs/audit_log.jsonl
	@echo "Cleaned. Run 'make all' to regenerate."
