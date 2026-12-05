.PHONY: run test bench docker-build docker-run

PYTHON ?= python

run:
	$(PYTHON) run.py

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

bench:
	PYTHONPATH=src $(PYTHON) -m yubi_bond_engine.cli --benchmark-count 10000

docker-build:
	docker build -t yubi-bond-pricing:latest .

docker-run: docker-build
	docker run --rm yubi-bond-pricing:latest
