# ArtCue: Do Artwork Emotion Models Rely on the Cues Viewers Cite?

Cue-reliance study on an ArtEmis subset (20,000 artworks). For each test annotation whose
explanation cites a colour/light, content or face/body cue, the cited cue is removed from the
image and compared with removing a matched uncited cue; the cue-reliance gap measures how much
more a probe's probability for the viewer's emotion falls for the cited cue.

ArtEmis licence is non-commercial: data, images and outputs stay on this machine.

## Layout
    README.md, pyproject.toml, Makefile, .gitignore, requirements-gpu.txt (CUDA torch install recipe)
    src/artcue/                  installable package (pip install --no-deps -e .)
      paths.py                   every path used by any script (ROOT = $ARTCUE_ROOT or the repo root)
      common.py                  shared code for steps 05-08 (constants, image prep, edits, controls, encoders)
    scripts/
      01_clean_data.py           cleaning -> data/processed/annotations_clean.csv, artworks.csv
      02_sample_for_tagging.py   300-item human annotation sample
      03_llm_tag_cues.py         Qwen3-8B cue tags (frozen prompt) -> data/processed/test_cues_llm.csv
      04_agreement.py            human kappa; LLM vs gold (P/R/F1, noun phrases)
      04b_build_adjudication.py  adjudication sheet
      04c_build_gold.py          data/annotation/gold_300.csv
      04d_robustness.py          LLM score on independently agreed items
      05_train_probes.py         frozen encoders + linear probes
      06_find_masks.py           SAM 3 masks for cited content / faces
      07_score_edits.py          edits, matched controls, gaps
      08_statistics.py           bootstrap CIs, H1-H3, mixed-effects model, S1-S6, figures (plan frozen 30 Nov)
      annotate_app.py            Streamlit annotation app
    config/face_words.txt        face-word sensitivity subset (frozen 30 Nov)
    data/                        not in git
      processed/                 annotations_clean.csv, artworks.csv, cleaning_report.json, test_cues_llm.csv
      annotation/                human annotation, gold, LLM evaluation (the former tagging/, layout unchanged)
        frozen/                  read-only originals, kappa_reported.csv, PROVENANCE.md
        backup_2026-11-29/ backup_2026-11-29_adjudicated/ backup_2026-11-29_adjudicated_v2/
                                 dated read-only backups (CHECKSUMS.txt)
        annotator_A.csv annotator_B.csv sample_key.csv PROMPT_FROZEN.txt
        gold_to_adjudicate.csv gold_300.csv
        llm_on_sample.csv llm_vs_gold_heldout.csv llm_errors_heldout.csv
        llm_vs_gold_summary_heldout.json robustness_independent_agreement.csv
        pilot_compare.csv pilot_compare_v2.csv pilot_compare_v3.csv   (stay: cited in PROVENANCE)
        .pilot_reviewed_A .pilot_reviewed_B                          (stay: used by annotate_app.py)
        archive/                 superseded annotation files (kept, not deleted)
    results/                     not in git
      features/ probes/ probe_metrics*.csv
      masks*/ masks_*.csv/json gaps*/ stats/   (created by steps 06-08)
      contact_sheets/            visual checks of edits
    docs/                        pipeline.md (step, inputs, outputs, command), ANNOTATION_APP.md
    tests/                       pytest: synthetic test of 08, checksums, paths
    logs/                        run logs (not in git)
    .venv-gpu/ .claude/          GPU environment, Claude Code settings (stay)
    _archive/                    anything else no longer used (kept, not deleted; not in git)
Superseded files: _archive/ and data/annotation/archive/, each with a MANIFEST.csv (sha256).

## Setup
    python -m venv .venv-gpu
    .venv-gpu/bin/pip install -r requirements-gpu.txt      # torch from the CUDA index first, see the file
    .venv-gpu/bin/pip install --no-deps -e . && .venv-gpu/bin/pip install pytest ruff statsmodels matplotlib

## Run
    make check      # compile + frozen checksums
    make test       # pytest
    make smoke      # Checkpoint B
    make full       # Checkpoint C (05-07)
    make stats      # step 08 (frozen analysis plan)
See docs/pipeline.md for every step's inputs, outputs and command.
# ArtCue
