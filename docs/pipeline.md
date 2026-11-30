# Pipeline

Run every command from the repository root with the project environment (`.venv-gpu/bin/python`,
written `python` below). All paths are defined in `src/artcue/paths.py`; set `ARTCUE_ROOT` to run
against another copy of the data. Frozen steps are marked; their outputs must not be regenerated.

| Step | Script | Inputs | Outputs | Command |
|---|---|---|---|---|
| 01 Clean | `scripts/01_clean_data.py` | ArtEmis subset CSV, image folder (`/workspace/datasets/ArtEmis-20k-v2/…`, read-only) | `data/processed/annotations_clean.csv`, `artworks.csv`, `cleaning_report.json` | `python scripts/01_clean_data.py --csv <subset.csv> --image-root <images> --out-dir data/processed/` |
| 02 Sample | `scripts/02_sample_for_tagging.py` | `data/processed/annotations_clean.csv` | `data/annotation/sample_key.csv`, `annotator_A.csv`, `annotator_B.csv` | `python scripts/02_sample_for_tagging.py --clean data/processed/annotations_clean.csv --out-dir data/annotation/` |
| Tag (humans) | `scripts/annotate_app.py` | `data/annotation/annotator_{A,B}.csv` | the same sheets, filled in | see `docs/ANNOTATION_APP.md` |
| 03 LLM tags (frozen prompt) | `scripts/03_llm_tag_cues.py` | `data/annotation/annotator_A.csv` (sample) or `data/processed/annotations_clean.csv` (test split); the prompt is in the script (frozen; recorded in `data/annotation/PROMPT_FROZEN.txt`) | `data/annotation/llm_on_sample.csv`; `data/processed/test_cues_llm.csv` | `python scripts/03_llm_tag_cues.py --input data/processed/annotations_clean.csv --split test --only-cue-analysis --output data/processed/test_cues_llm.csv` |
| 04 Agreement | `scripts/04_agreement.py` | annotator sheets; `gold_300.csv`, `llm_on_sample.csv` | `kappa_humans.csv`, `gold_to_adjudicate.csv`; `llm_vs_gold_heldout.csv`, `llm_errors_heldout.csv`, `llm_vs_gold_summary_heldout.json` | `python scripts/04_agreement.py llm --gold data/annotation/gold_300.csv --llm data/annotation/llm_on_sample.csv --exclude-ids data/annotation/PROMPT_FROZEN.txt --out-dir data/annotation/` |
| 04b Adjudication sheet | `scripts/04b_build_adjudication.py` | `data/annotation/backup_2026-11-29/` | `data/annotation/gold_to_adjudicate.csv` | `python scripts/04b_build_adjudication.py --backup data/annotation/backup_2026-11-29 --out data/annotation/gold_to_adjudicate.csv` |
| 04c Gold (final, read-only) | `scripts/04c_build_gold.py` | `data/annotation/backup_2026-11-29_adjudicated_v2/`, `PROMPT_FROZEN.txt` | `data/annotation/gold_300.csv` | `python scripts/04c_build_gold.py --backup data/annotation/backup_2026-11-29_adjudicated_v2 --dev-ids data/annotation/PROMPT_FROZEN.txt --out data/annotation/gold_300.csv` |
| 04d Robustness | `scripts/04d_robustness.py` | `frozen/annotator_{A,B}_original.csv`, `gold_300.csv`, `llm_on_sample.csv`, archived suggestions and review-app DB | `data/annotation/robustness_independent_agreement.csv` | `python scripts/04d_robustness.py --out data/annotation/robustness_independent_agreement.csv` |
| 05 Probes | `scripts/05_train_probes.py` | `data/processed/artworks.csv`, `annotations_clean.csv`, images | `results/features/<enc>.npz`, `results/probes/<enc>.pt`, `results/probe_metrics.csv` | `make probes` (smoke: `make probes-smoke`; reuse features: add `--reuse-features`) |
| 06 Masks (SAM 3, gated) | `scripts/06_find_masks.py` | `data/processed/test_cues_llm.csv`, `artworks.csv`, images | `results/masks/<artwork>.npz`, `results/masks_index.csv`, `results/masks_summary.json` | `make masks` (smoke: `make masks-smoke`) |
| 07 Edits and gaps | `scripts/07_score_edits.py` | `test_cues_llm.csv`, `artworks.csv`, `results/masks*`, `results/probes/`, `config/face_words.txt` | `results/gaps/gaps.csv`, `gap_summary.csv`, `parts/`; `results/contact_sheets/<run>/` | `make gaps` (smoke: `make gaps-smoke`) |
| 08 Statistics (plan frozen 30 Nov) | `scripts/08_statistics.py` | `results/gaps/gaps.csv`, `results/masks_index.csv` | `results/stats/` (primary_gaps, h2_differences, hypotheses, sensitivity, mixed_model_*, counts.json, fig1-3 .png/.pdf) | `make stats` (smoke: `make stats-smoke`) |

Checkpoints: `make smoke` (B: 05-07 on small subsets), `make full` (C: 05-07 on the full test split), then `make stats`.
Checks: `make check` (compile + frozen checksums), `make test` (pytest), `make lint` (ruff, report only).
