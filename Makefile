# ArtCue - run from the repository root.  `make help` lists the targets.
PY ?= .venv-gpu/bin/python
LOG := logs
S := scripts

.PHONY: help check test lint smoke full probes-smoke masks-smoke gaps-smoke stats-smoke probes masks gaps stats clean-pycache

help:
	@echo "make check        compile all code and verify frozen checksums"
	@echo "make test         pytest (synthetic 08 test, checksums, paths)"
	@echo "make lint         ruff check (report only)"
	@echo "make smoke        Checkpoint B: 300 artworks/split probes, 20-artwork masks and gaps"
	@echo "make full         Checkpoint C: probes, masks, gaps on the full test split (stats: make stats)"
	@echo "make probes|masks|gaps|stats   run one full stage"
	@echo "make clean-pycache       remove __pycache__ folders only (never data)"

check:
	$(PY) -m py_compile src/artcue/*.py $(S)/*.py tests/*.py
	cd data/annotation/frozen && sha256sum -c CHECKSUMS.txt

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check --exit-zero --statistics src scripts tests

smoke: probes-smoke masks-smoke gaps-smoke

probes-smoke:
	mkdir -p $(LOG); $(PY) $(S)/05_train_probes.py --limit 300 2>&1 | tee $(LOG)/05_smoke.log
masks-smoke:
	mkdir -p $(LOG); $(PY) $(S)/06_find_masks.py --limit-artworks 20 2>&1 | tee $(LOG)/06_smoke.log
gaps-smoke:
	mkdir -p $(LOG); $(PY) $(S)/07_score_edits.py --limit-artworks 20 --probe-suffix _limit300 --contact 15 2>&1 | tee $(LOG)/07_smoke.log
stats-smoke:
	mkdir -p $(LOG); $(PY) $(S)/08_statistics.py --gaps results/gaps_limit20/gaps.csv --masks-index results/masks_index_limit20.csv --out-dir results/stats_limit20 --bootstrap 2000 2>&1 | tee $(LOG)/08_smoke.log

full: probes masks gaps

probes:
	mkdir -p $(LOG); $(PY) $(S)/05_train_probes.py 2>&1 | tee $(LOG)/05_full.log
masks:
	mkdir -p $(LOG); $(PY) $(S)/06_find_masks.py 2>&1 | tee $(LOG)/06_full.log
gaps:
	mkdir -p $(LOG); $(PY) $(S)/07_score_edits.py --contact 100 2>&1 | tee $(LOG)/07_full.log
stats:
	mkdir -p $(LOG); $(PY) $(S)/08_statistics.py 2>&1 | tee $(LOG)/08_full.log

clean-pycache:
	find . -name __pycache__ -type d -not -path './.venv-gpu/*' -prune -exec rm -r {} +
