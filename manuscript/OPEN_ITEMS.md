# Open items before submission

Every marker left in `main.md` / `main.docx`, plus items that need a decision but have no marker in the text.
Markers are written in `main.src.md`; rebuild after editing (see README.md).

## [AUTHORS DECIDE]

1. Author block: Nawazish Hussain, affiliation, email (front matter).
2. Author block: Prof. Lu Shih-Yun, affiliation, email (front matter).
3. Corresponding author (front matter).
4. Data availability: repository, access conditions and licence for cue tags, gold labels, code and aggregated results.
5. Conflict-of-interest statement.
6. Funding statement.
7. Acknowledgements.

## [CONFIRM ...]

1. **[CONFIRM VERSION]** (Sections 3.1 and 6, two occurrences): ArtEmis version of the 20k subset; v1.0 assumed. To be confirmed with whoever built ArtEmis-20k-final (the draft's author note says the evidence points to v1.0).
2. **TIIS abstract limit and keywords** (Abstract): the TIIS site returned HTTP 403, so the limits are unknown. The abstract is 252 words, with 6 keywords.
3. **Blind review** (front matter): if TIIS review is double-blind, remove the author block before submission.
4. **TIIS AI-tools policy** (Statements): check the disclosure wording against the policy; add an acknowledgement line if required.
5. **Ethics** (Statements): whether the authors' institution needs an ethics statement or exemption for annotation of existing public data by the authors.
6. **Contributions wording** (Section 1): the task said to use "the three contributions from the README/brief". The README has none and the brief is not in the repository, so the three contributions were written from the draft's content. Check them against the brief.
7. **Maximum L\* change of 0.24** (Section 3.5): this comes from the draft only. No results file or log in the repository records it.
8. **Visual checks** (Section 3.5): the draft says "about 100 randomly chosen edits per type". PROVENANCE.md line 154 records 20 random contact sheets per cue, so the manuscript uses 20 per cue.

## [CITATION NEEDED]

These could not be verified in OpenAlex/arXiv (2 Dec 2026), so no entry was added to `references.bib`.

1. **EDCT** (Section 2): the emotion counterfactual method named in the task. No matching work was found under "EDCT".
2. **Widhoelzl & Takmaz** (Section 2): colour and emotion in art. No matching work was found under these author names.
3. **Difference hash (dHash)** (Section 3.1): near-duplicate detection. dHash is usually cited to a blog post rather than a paper.
4. **Colour–emotion associations in image–text training data** (Section 5): supports a hypothesis in the Discussion. Either cite a source or drop the clause.

## Items without a marker in the text

- **Reference style.** The TIIS guidelines could not be read (HTTP 403), so `main.docx` uses pandoc's default Chicago author-date style. Switch to the TIIS style (a CSL file or the TIIS template) once known.
- **Template and length.** Same reason: the manuscript is a standard single-column article. Body prose is about 5,500 words, plus 9 tables and 4 figures. The draft's author note suggests moving the full LLM table and the strict probe accuracies to an appendix if TIIS limits length.
- **Related-work descriptions.** Each cited work was checked for title, authors, year and DOI. The descriptions in Section 2 go no further than those titles and abstracts. Before submission, read AGSR, EmoSEM, IECLA and Padó & Thomas and adjust the one-line characterisations.
- **SAM 3 citation year.** The arXiv preprint is 2025 and the ICLR version is 2026. Both are in the .bib note; choose one.
- **Draft numbers corrected to their sources** (listed in the report and in numbers_audit.csv). The draft PDF is not edited.
