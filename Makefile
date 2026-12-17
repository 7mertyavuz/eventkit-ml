PYTHON ?= python3

.PHONY: install test demo
install:
	$(PYTHON) -m pip install -e ".[test]"

test:
	PYTHONPATH=src $(PYTHON) -m pytest tests -v

demo:
	PYTHONPATH=src $(PYTHON) examples/compare_codings.py
