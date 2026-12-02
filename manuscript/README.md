# Manuscript: "Do Artwork Emotion Models Rely on the Cues Viewers Cite?"

Target: KSII Transactions on Internet and Information Systems (TIIS). The guidelines site returned HTTP 403 on 2 Dec 2026, so this
is a standard single-column layout; see OPEN_ITEMS.md.

- `main.src.md`: the source to edit. Every study number is a placeholder `{{key|format}}` filled from the result files.
- `main.md`: rendered manuscript (generated; do not edit by hand).
- `main.docx`: Word version built with pandoc (citeproc, references.bib).
- `references.bib`: verified references only (OpenAlex/arXiv, 2 Dec 2026).
- `numbers_audit.csv`: one row per number in the manuscript: section, as written, source file, locator, source value, match.
- `figures/`: copies of results/stats/fig1-3 and results/exploratory/colour_specificity_forest.
- `OPEN_ITEMS.md`: every [CONFIRM ...], [AUTHORS DECIDE] and [CITATION NEEDED] marker.
- `tools/build_manuscript.py`: renders main.md and writes the audit (reads results and data read-only; writes only in manuscript/).
- `tools/draft_extracted.txt`: text of `docs/ArtCue paper Method sections (draft).pdf` (sha256 9afea2a4...), the source of Sections 3-4.

Rebuild (QA venv, never .venv-gpu):

    .venv-qa/bin/python -I manuscript/tools/build_manuscript.py
    cd manuscript && ../.venv-qa/bin/python -I -c "import pypandoc; pypandoc.convert_file('main.md','docx',outputfile='main.docx',extra_args=['--citeproc','--resource-path=.'])"

The build fails if any audited number does not match its source or if a digit is left in the text outside a placeholder.
