# ArtCue - run from ~/ArtCue.  `make help` lists the targets.
PY ?= .venv-gpu/bin/python
LOG := logs

.PHONY: help check smoke full probes-smoke masks-smoke gaps-smoke probes masks gaps clean-pycache

help:
	@echo "make check        compile all scripts and verify frozen checksums"
	@echo "make smoke        Checkpoint B: 300 artworks/split probes, 20-artwork masks and gaps"
	@echo "make full         Checkpoint C: probes, masks, gaps on the full test split"
	@echo "make probes|masks|gaps   run one full stage"
	@echo "make clean-pycache       remove __pycache__ folders only (never data)"

check:
	$(PY) -m py_compile common.py 0*.py annotate_app.py
	cd tagging/frozen && sha256sum -c CHECKSUMS.txt

smoke: probes-smoke masks-smoke gaps-smoke

probes-smoke:
	mkdir -p $(LOG); $(PY) 05_train_probes.py --limit 300 2>&1 | tee $(LOG)/05_smoke.log
masks-smoke:
	mkdir -p $(LOG); $(PY) 06_find_masks.py --limit-artworks 20 2>&1 | tee $(LOG)/06_smoke.log
gaps-smoke:
	mkdir -p $(LOG); $(PY) 07_score_edits.py --limit-artworks 20 --probe-suffix _limit300 --contact 15 2>&1 | tee $(LOG)/07_smoke.log

full: probes masks gaps

probes:
	mkdir -p $(LOG); $(PY) 05_train_probes.py 2>&1 | tee $(LOG)/05_full.log
masks:
	mkdir -p $(LOG); $(PY) 06_find_masks.py 2>&1 | tee $(LOG)/06_full.log
gaps:
	mkdir -p $(LOG); $(PY) 07_score_edits.py --contact 100 2>&1 | tee $(LOG)/07_full.log

clean-pycache:
	find . -name __pycache__ -type d -prune -exec rm -r {} +
