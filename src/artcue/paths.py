"""Every file and folder path used by the ArtCue scripts.

ROOT is $ARTCUE_ROOT if set, otherwise the repository root found from this file's location
(src/artcue/paths.py -> two levels up from the package). All other paths derive from ROOT.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = os.path.abspath(os.environ.get("ARTCUE_ROOT") or Path(__file__).resolve().parents[2])

# ---------------------------------------------------------------- top-level folders
DATA = os.path.join(ROOT, "data")
PROCESSED = os.path.join(DATA, "processed")
ANNOTATION_DIR = os.path.join(DATA, "annotation")
RESULTS = os.path.join(ROOT, "results")
CONFIG = os.path.join(ROOT, "config")
LOGS = os.path.join(ROOT, "logs")
ARCHIVE = os.path.join(ROOT, "_archive")

# ---------------------------------------------------------------- processed data (step 01, 03)
ANNOTATIONS = os.path.join(PROCESSED, "annotations_clean.csv")
ARTWORKS = os.path.join(PROCESSED, "artworks.csv")
CLEANING_REPORT = os.path.join(PROCESSED, "cleaning_report.json")
TEST_CUES = os.path.join(PROCESSED, "test_cues_llm.csv")

# ---------------------------------------------------------------- results (steps 05-08)
FEATURES_DIR = os.path.join(RESULTS, "features")
PROBES_DIR = os.path.join(RESULTS, "probes")
MASKS_DIR = os.path.join(RESULTS, "masks")
GAPS_DIR = os.path.join(RESULTS, "gaps")
STATS_DIR = os.path.join(RESULTS, "stats")
CONTACT_DIR = os.path.join(RESULTS, "contact_sheets")

# ---------------------------------------------------------------- config
FACE_WORDS = os.path.join(CONFIG, "face_words.txt")

# ---------------------------------------------------------------- annotation (steps 02-04d, annotation app)
FROZEN_DIR = os.path.join(ANNOTATION_DIR, "frozen")
PROVENANCE = os.path.join(FROZEN_DIR, "PROVENANCE.md")
PROMPT_FROZEN = os.path.join(ANNOTATION_DIR, "PROMPT_FROZEN.txt")
GOLD = os.path.join(ANNOTATION_DIR, "gold_300.csv")
LLM_ON_SAMPLE = os.path.join(ANNOTATION_DIR, "llm_on_sample.csv")
BACKUP_DIRS = [os.path.join(ANNOTATION_DIR, d) for d in
               ("backup_2026-11-29", "backup_2026-11-29_adjudicated", "backup_2026-11-29_adjudicated_v2")]
SUGGESTIONS = os.path.join(ANNOTATION_DIR, "archive", "claude_suggestions_2026-11-28",
                           "gold_to_adjudicate_with_suggestions.csv")
REVIEW_DB = os.path.join(ARCHIVE, "2026-11-30", "annotation_review_app", "review_progress.sqlite3")
ANNOTATOR_KEYS = os.path.join(ROOT, ".annotator_keys.json")  # secret; git-ignored; may not exist

# outputs that are created by a later step and may not exist yet
EXPECTED_OUTPUTS = {MASKS_DIR, GAPS_DIR, STATS_DIR, ANNOTATOR_KEYS}
