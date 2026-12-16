PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
export PYTHONPATH := $(CURDIR)/src$(if $(PYTHONPATH),:$(PYTHONPATH))
RANK = $(PYTHON) -m avito_ranker
VERSION ?= 9
DAYS ?= 4
GAP ?= 0
WORKERS ?= 5
THREADS ?= 5
SPLIT = --version $(VERSION) --day $(DAYS) --gap $(GAP)
RESOURCES = --workers $(WORKERS) --threads $(THREADS)

.PHONY: help test eda validate check submit verify profile ablation

help:
	$(RANK) --help

test:
	$(PYTHON) -m unittest discover -s tests -t . -v

eda:
	$(RANK) eda

validate:
	$(RANK) validate $(SPLIT) $(RESOURCES) $(ARGS)

check:
	$(RANK) check $(SPLIT) --workers $(WORKERS) $(ARGS)

submit:
	$(RANK) submit --version $(VERSION) $(RESOURCES) $(if $(BASE_CSV),--base-csv "$(BASE_CSV)") $(ARGS)

verify:
	$(RANK) verify --version $(VERSION) $(ARGS)

profile:
	$(RANK) profile

ablation:
	$(PYTHON) scripts/ablation.py $(ARGS)
