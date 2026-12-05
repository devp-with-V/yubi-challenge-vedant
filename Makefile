.DEFAULT_GOAL := run
PYTHON ?= python

.PHONY: run test bench lint data
run:
	$(PYTHON) -m yubi_p2.cli run --config config/default.yaml
test:
	$(PYTHON) -m pytest -q
bench:
	$(PYTHON) -m yubi_p2.cli bench --config config/default.yaml
lint:
	$(PYTHON) -m ruff check src tests scripts
data:
	$(PYTHON) scripts/derive_real_stats.py --config config/default.yaml

