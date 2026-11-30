.PHONY: all audit test
all:
	python3 run_all.py
audit:
	python3 02_scripts/08_phase1_audit_gate.py
test:
	python3 -m pytest -q 02_scripts/tests
