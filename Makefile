# Reproduce every figure and table of the paper:  make all   (about 2 minutes)
PY ?= python
MAKEFLAGS += -j3

.PHONY: all data simulations application sim-poc sim-evidence app-poc app-evidence test clean

all: simulations application

data:                             ## Section 4.1: panel from the raw OPEC / World Bank files
	$(PY) scripts/00_build_dataset.py

simulations: sim-poc sim-evidence ## Section 3 + Appendix B (Figs. 1-5, 10-13), a few seconds
sim-poc:
	$(PY) scripts/01_simulation_pns_pn_ps.py
sim-evidence:
	$(PY) scripts/02_simulation_pns_evidence.py

application: app-poc app-evidence ## Section 4 (Eqs. 54-68, Figs. 6-9, 14-17)
app-poc: data
	$(PY) scripts/03_application_poc.py
app-evidence: data
	$(PY) scripts/04_application_pns_evidence.py

test:                             ## unit tests; the paper-number tests need `make all` first
	$(PY) -m pytest -q

clean:
	rm -rf results/figures/* results/tables/* data/processed/*
