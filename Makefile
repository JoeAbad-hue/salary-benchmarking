.PHONY: install build test
install:
	pip install -r requirements.txt
build:
	python scripts/make_notebooks.py && python scripts/build_all.py
test:
	python -m pytest -q
