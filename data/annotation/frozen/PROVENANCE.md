# Provenance of the hand-tagged cue labels

Frozen 2026-11-26, about 23:10 UTC (2026-11-27 07:10 UTC+8). All times are UTC. UTC+8 is given in brackets where it matters. Times come from the sheets' `tagged_at` column, which the annotation app fills from the server clock (UTC). They also come from file times, the app logs and the VS Code save history on the server.

## Files in this folder

| File | What it is |
|---|---|
| `annotator_A_original.csv`, `annotator_B_original.csv` | The labels as they stood at the main-pass agreement run (26 Nov 09:10). They were **rebuilt** (see below), because no backup was taken before the revisions. Use these for inter-annotator reliability. |
| `annotator_A_revised.csv`, `annotator_B_revised.csv` | Byte-for-byte copies of `tagging/annotator_A.csv` and `annotator_B.csv` at the freeze, after the BEYOND/UNCLEAR revisions. They are input to adjudication, **not** a reliability measure. |
| `kappa_reported.csv` | Cohen's kappa per label from the original files: main pass T031–T300 (n = 270), and the same excluding B's 7 early items (n = 263). |
| `gold_to_adjudicate_at_run.csv` | The adjudication sheet written at the agreement run (189 items). It is the exact source for the rebuilt originals, and is kept here because `tagging/gold_to_adjudicate.csv` has been regenerated. |
| `CHECKSUMS.txt` | SHA-256 of every file above. This file (PROVENANCE.md) is not in it, so it can still be edited. |

`tagging/gold_to_adjudicate.csv` was regenerated at the freeze from the revised files. It lists 176 items where A and B still differ on labels or noun phrase, with empty `final_labels` and `final_noun_phrase` columns.

## Timeline

| When (UTC) | Event |
|---|---|
| 23 Nov 07:15 | 300 test-split explanations sampled (`sample_key.csv`): T001–T030 pilot, T031–T300 main pass. Each annotator sees the main items in a different shuffled order. |
| 23 Nov 11:44 | LLM prompt frozen (`PROMPT_FROZEN.txt`). |
| 24 Nov 14:51–17:12 | Annotation app started and restarted three times (`logs/annot-app.log`). |
| 24 Nov 16:11 | **Pilot round 1** compared (`pilot_compare.csv`): A and B agree on 15 of 30 pilot items. |
| 24 Nov 17:02:55–17:15:01 [25 Nov 01:02–01:15 UTC+8] | **B tags 7 main items early**: T265, T095, T132, T195, T179, T241, T247. This was before the pilot review was finished and before B's main pass was unlocked. The app was restarted at 17:12:32, partway through these saves. |
| 24 Nov 17:56 | **Pilot round 2** compared (`pilot_compare_v2.csv`): 12 of 30 agree. |
| 24 Nov 23:10 [25 Nov 07:10 UTC+8] | **Pilot round 3** compared (`pilot_compare_v3.csv`): 28 of 30 agree. The pilot review counts as complete from 25 Nov 07:00 UTC+8 (24 Nov 23:00 UTC). |
| 24 Nov 23:19 | A unlocks the main pass (`.pilot_reviewed_A`). |
| 25 Nov 04:56 [12:56 UTC+8] | B unlocks the main pass (`.pilot_reviewed_B`). |
| 25 Nov 02:19 – 11:03 | A's main pass (from the saves that survive). |
| 24 Nov 17:02 – 26 Nov 08:24 | B's main pass, including the 7 early items (from the saves that survive). |
| 26 Nov 09:10 | **Main-pass agreement run** (`04_agreement.py humans`): kappa per label (`kappa_humans.csv`), and an adjudication sheet listing 189 items where labels or noun phrase differ. |
| 26 Nov 10:24 – 22:59 | **BEYOND/UNCLEAR revisions** (details below). |
| 26 Nov 22:21 | App restarted with a blind BEYOND review mode and per-annotator access keys. The mode was **not used**: the sheets have no `BEYOND_v2` column. |
| 26 Nov ~23:10 | Freeze. The live sheets match the revised copies here byte for byte. |

## B's 7 early items

Kappa is reported both with and without these items (`kappa_reported.csv`).

As of the freeze:

| Item | Labels at the run | Labels at the freeze | Re-tagged? |
|---|---|---|---|
| T265 | CONTENT | CONTENT | No |
| T095 | CONTENT; FACE_BODY | CONTENT; FACE_BODY | Re-saved in the app on 26 Nov 10:24 (CONTENT removed), then CONTENT was put back by hand at about 22:45–22:59. It ends up as at the run. |
| T132 | CONTENT; FACE_BODY | CONTENT; FACE_BODY; STYLE_FORM | Changed by hand on 26 Nov (22:19–22:59) |
| T195 | COLOUR_LIGHT; CONTENT | COLOUR_LIGHT; CONTENT | Labels unchanged. The noun phrase was edited by hand (`mountain, sky` → `mountain, sky, weeds`). |
| T179 | COLOUR_LIGHT; CONTENT; STYLE_FORM | CONTENT; FACE_BODY; STYLE_FORM | Changed by hand on 26 Nov (22:19–22:59) |
| T241 | COLOUR_LIGHT; CONTENT | COLOUR_LIGHT; CONTENT | No |
| T247 | CONTENT | CONTENT | No |

Hand edits don't update `tagged_at`. For the unchanged items there is no record of whether B looked at them again.

## Pronoun rule

> Pronoun rule (added during the main pass, 25 Nov 2026, about 10:26 UTC+8 / 02:26 UTC): if a figure in a CONTENT or FACE_BODY cue is referred to only by a pronoun (he/him/his, she/her, they/them/their), the noun phrase is a plain figure word instead: man, woman, people, or person / figure if unclear. This is the only exception to copying words from the sentence; it exists because the noun phrase is the SAM 3 text prompt. It affects noun phrases only, not labels, so it does not change kappa.
>
> (Filled in 29 Nov 2026.) It is not written in the codebook text in the app (`annotate_app.py`), the README or the pilot comparison files.

What the data shows: the codebook says "for faces name the figure ('man')". After the agreement run, B changed T040's noun phrase from `man (he)` to `man` by hand. B's T063 still reads `woman (she)` at the freeze, while A has `woman`, so T063 is in the adjudication sheet.

## BEYOND/UNCLEAR revisions (not blind; treated as adjudication)

After the agreement run, both annotators revised BEYOND and UNCLEAR. They mostly did this by editing their sheets directly on the server, and partly through the app's normal tagging page. **No backup was taken first.**

- **A:**
  - App re-saves of 43 items: 26 Nov 14:21–14:49, and 16:03–16:04 (T055, T107).
  - Hand edits, saved in VS Code at 15:18 and 22:32. Two item IDs were mistyped, `TT075` and `220`, and then fixed at 22:32.
- **B:**
  - App re-saves of 17 items: 26 Nov 10:24–10:44, 15:54–16:00 and 16:55.
  - Hand edits, saved in VS Code at 22:09, 22:19, 22:45 and 22:59. The 22:45 and 22:59 saves changed 58 label cells, and 54 of those changes removed BEYOND.

**The revisions were not blind.** Both sheets sit side by side in `tagging/`, and the revision step had no mechanism to hide the other annotator's labels. Of B's 58 changes after 22:19, 54 now match A's labels. B's main-pass BEYOND count went from 93 to 36, exactly A's count, and they now share BEYOND on 32 of those 36 items. Of the 34 items where A has BEYOND now and B had it at 22:19, B kept 32. So the revised labels are treated as a **first adjudication step**, not as independent annotation. Reliability is reported from the original files only. For reference only, the revised files give main-pass BEYOND kappa 0.872, against 0.449 originally.

### Label changes, run → freeze

**A (19 items)**
- BEYOND 0→1: T007, T012.
- BEYOND 1→0: T024, T029, T044, T048, T069, T102, T143, T145, T150, T170, T172, T179, T190, T234, T274.
- BEYOND→UNCLEAR: T055, T107.

**B (76 items)**
- BEYOND 0→1: T012, T159, T175, T223, T282.
- BEYOND 1→0 (61 items): T023, T024, T029, T039, T044, T045, T047, T054, T060, T065, T068, T070, T076, T077, T079, T082, T091, T092, T093, T100, T101, T102, T119, T121, T123, T126, T131, T135, T143, T145, T147, T150, T160, T161, T167, T170, T176, T178, T186, T187, T190, T191, T206, T210, T211, T213, T227, T234, T238, T248, T262, T267, T269, T270, T274, T275, T280, T283, T284, T296, T298.
- BEYOND→UNCLEAR: T055, T107, T134.

### Changes outside BEYOND/UNCLEAR

These were made in the same revision step. They are input to adjudication and are not reflected in the reliability figures.

| Annotator | Item | Change |
|---|---|---|
| A | T242 | noun phrase `lynching` → `lynching, Jesus Christ` |
| A | T075, T220 | item IDs mistyped as `TT075` and `220`, fixed before the freeze |
| A and B | T122 | noun phrase: the two matched at the run, but both re-saved the item afterwards. They now differ (A `people,forest`, B `painting, people, light, forest`), and the run value is lost. |
| B | T081 | STYLE_FORM 1→0 |
| B | T132 | STYLE_FORM 0→1 (early item) |
| B | T165 | STYLE_FORM 1→0 |
| B | T179 | COLOUR_LIGHT 1→0, FACE_BODY 0→1 (early item) |
| B | T217 | STYLE_FORM 0→1 |
| B | T260 | COLOUR_LIGHT 0→1 |
| B | T273 | CONTENT 1→0; noun phrase `people, colors, places` removed |
| B | T040 | noun phrase `man (he)` → `man` (pronoun rule) |
| B | T195 | noun phrase `mountain, sky` → `mountain, sky, weeds` (early item) |
| B | T095 | CONTENT 1→0 in the app, then put back by hand (no net change) |

## How the original files were rebuilt

No copy of the sheets used in the agreement run survives. Their MD5 checksums were recorded at the run (A `8f34cfd8…`, B `cfbc82a0…`), but not their contents.

- **Labels on the 189 items in the run's adjudication sheet:** exact, both annotators' full label sets taken from that sheet.
- **Labels on the other 111 items:** A and B had identical labels at the run. Where both annotators later made the same change, the original was taken from the VS Code save history, or from the one annotator who didn't change it. Twelve item-label cells were set this way: T007, T012, T024, T029, T044, T055, T107, T145, T165, T170, T234, T260.
- **Validation:** `04_agreement.py humans` run on the rebuilt files reproduces `kappa_humans.csv` from the run exactly: all 18 rows (pilot, main, all × 6 labels), including prevalence, percent agreement and kappa.
- **Noun phrases and notes:**
  - Exact for the 189 items in the run's sheet.
  - For the other items they come from the earliest save that survives (A 26 Nov 15:18, B 26 Nov 22:09) and are marked "not verified" in the `reconstruction` column. Running the agreement step on the rebuilt files reproduces the run's adjudication sheet exactly, apart from T122 (see above).
- **`tagged_at`:** left blank where the item was re-saved after the run, because the original time was overwritten.

## Post-freeze re-review (added 29 Nov 2026)

28-29 Nov 2026: both annotators re-reviewed nearly all 300 items in the annotation app after kappa was computed, not blind to each other. Neither annotator saw the tagging model's output. These revisions are treated as adjudication input. Reported kappa is from the frozen 26 Nov originals and is unchanged. Current sheets backed up in tagging/backup_2026-11-29/.

The review app does not load LLM output. Its "suggested decisions" are static `suggested_*` columns in `annotation_review_app/gold_to_adjudicate_with_suggestions.csv`, read by `load_source()` in `app.py`. That file has no `llm_` columns, and the app's progress database had no saved decisions as of 29 Nov.

Literal 'empty'/'Empty' noun phrases (15 rows) are read as blank by the gold-building script; the sheets are not edited.

29 Nov 2026: noun-phrase convention confirmed: pronouns become man/woman/people; 'empty' means CONTENT/FACE_BODY with no nameable object or figure, read as blank in scoring. The app check rejecting 'empty' was removed. AI-assistant suggestions were archived and are not used for adjudication; adjudication follows the 22 Nov codebook.

29 Nov 2026: annotation_review_app/ found missing; 0 decisions had been saved in it; it was not used for adjudication.
29 Nov 2026: adjudication limited to label disagreements on held-out items (tagging/gold_to_adjudicate_short.csv). Prompt-development items are not scored, so they are not adjudicated. Noun phrases are not adjudicated: in the held-out evaluation the LLM noun phrase counts as a match if it matches either annotator's noun phrase (after normalising case, spacing, separators and order; pronouns he/she/they -> man/woman/people; 'empty' = blank).

29 Nov 2026: adjudication done by both annotators updating their own sheets until held-out labels agreed; adjudicated sheets backed up in tagging/backup_2026-11-29_adjudicated_v2/ (gold_300.csv sha256 recorded there). The 7 held-out items still disagreeing at the second check were resolved by annotator B adopting annotator A's labels; B's blank noun phrases on T169 and T212 are read as 'empty'. gold_300.csv built from agreed labels and frozen before LLM scoring. Reported kappa is from the 26 Nov originals and is unchanged.

30 Nov 2026: face-word sensitivity subset defined (config/face_words.txt, sha256 9249b3fff4529b7a883a6b23079877de099d882d9658f89a3e13b19037c112b7) before running 07: FACE_BODY annotations whose explanation contains one of these words. Defined after seeing held-out LLM scores (FACE_BODY precision 0.415); reported as a post-hoc sensitivity analysis.

30 Nov 2026: robustness check of the held-out LLM evaluation on items where A and B agreed independently in the 26 Nov frozen originals, plus gold vs AI-assistant suggestions on the 176 review-app items: tagging/robustness_independent_agreement.csv (sha256 234deb2e2d36ba07c7f25ab319fc5bd0a6ea049b6e50e6b356f34204954caaeb), made by 04d_robustness.py (sha256 ccf16009d11818389ab3a0da35dacacb7ca8e5cc0ac1695a82c4f67888cc0220).

30 Nov 2026: project tidied; non-essential files moved to _archive/2026-11-30/ (manifest with sha256); no annotation data, backups or frozen files moved or deleted.
30 Nov 2026, correction: the 29 Nov entries stating that annotation_review_app/ was not used and that AI-assistant suggestions were not used are incorrect. The app was reinstalled on 29 Nov at about 08:19 UTC and used to adjudicate all 176 disputed items (decisions saved 08:30-14:11 UTC). The annotator sheets were then updated to match those decisions from 14:23 UTC; gold equals the app decisions on 176/176 items. The app could show suggestions from a general-purpose AI assistant (file sha256 d640ac75..., written from the two annotation sheets and the codebook before any tagging-model output was seen); whether they were revealed is not recorded. Gold equals the suggestion on 142/176 items (81%); the suggestions matched annotator A's labels on 149/176. The tagging model's output was not seen during adjudication. Robustness check: tagging/robustness_independent_agreement.csv.
30 Nov 2026: annotation_review_app/ was moved to _archive/2026-11-30/annotation_review_app/ (see MANIFEST.csv); earlier entries refer to its old path.
In the 30 Nov correction, 'annotator A's labels' means A's 26 Nov revised sheet as shown in the app (149/176); against A's 29 Nov sheet it is 151/176.
30 Nov 2026: analysis plan frozen before any gap results existed: 08_statistics.py (sha256 ca22b80e5d857feb61b1606cc60045f7100228fd96a8e2ca818f36c3d1359989) - primary variants desat/blur/blur, ctrl_matched rows, artwork-cluster bootstrap (10,000), H1-H3 and refutation rule as in the script, mixed model gap ~ cue + emotion_entropy + z(LPIPS) + emotion + (1|artwork); sensitivity analyses S1-S6 (S2 post-hoc).
30 Nov 2026: path fix only (no analysis change): 04d_robustness.py line 27, DB "annotation_review_app/review_progress.sqlite3" -> "_archive/2026-11-30/annotation_review_app/review_progress.sqlite3" (new sha256 9f98ed8f8fa0e2a5eeb4a8ae4dea71aeb48385888afce3640d594d6f25946805); rerun reproduces tagging/robustness_independent_agreement.csv exactly.
30 Nov 2026: project layout finalised to README; moved files listed in _archive/2026-11-30/MANIFEST.csv and tagging/archive/MANIFEST.csv; no annotation data, backups or frozen files deleted.
30 Nov 2026: tagging/gold_to_adjudicate_short.csv (named on line 131) went missing on 29 Nov and was never used: adjudication was done in annotation_review_app/ and then copied into the annotator sheets (see the 30 Nov correction). It can be rebuilt from tagging/gold_to_adjudicate.csv (69 held-out rows with label disagreements).
30 Nov 2026: project restructured to a package layout (src/artcue, scripts/, data/, results/). Path map: out/ -> data/processed/ (cleaned data) and results/ (features, probes, metrics); tagging/ -> data/annotation/ (moved as one unit, internal paths unchanged); outputs/contact_sheets/ -> results/contact_sheets/; scripts -> scripts/. Earlier entries use the old paths. Code changes were imports and paths only. Deviation from the frozen analysis plan: 08_statistics.py changed hash from ca22b80e... to 3763e9414521ff9e13d76b8575289b7ec3425645201e0f8152d157e5cc155772 with imports/paths only; equivalence verified (identical outputs on the frozen synthetic test; see _archive/equivalence_before/ and _after/). All script hashes before/after are in _archive/2026-11-30/restructure_hashes.csv.
30 Nov 2026: temporary and regenerable files deleted (caches, build metadata, superseded test/launch outputs); list with sha256 in _archive/DELETED_2026-11-30.csv. No data, annotation records, backups, frozen files or provenance evidence were deleted.
30 Nov 2026: read-only extra evaluation (no training, no data changes): results/probe_eval_extra.csv (sha256 a31743c22be7038e60dffdbe5666dd05d5e6d3f7d0fee5b8732f04185ffe9a40; tie-aware and untied-only test accuracy of the saved full-run probes, existing accuracy reproduced) and results/human_loo.json (sha256 fd4ec5a50359a754360b70ca2e27ab3b1a95db3536fd3f0ef54631d3ca270106; leave-one-out human accuracy on the test split, tie-aware and seeded strict), made by scripts/05b_probe_eval_extra.py (sha256 eeca34edef793caa2c086666bf2486257825b13b26016ad804eed967c6656d73). Post-hoc reference figures, not part of the frozen analysis plan.
30 Nov 2026: SAM 3 weights downloaded after gated access was granted (facebook/sam3 revision 3c879f39826c281e95690f02c7821c4de09afae7; sam3.pt sha256 9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e; config.json sha256 4616385e4b21f2e5e22c875b65679185cbccfa95de42542b9166f7dc3d57160f; log logs/sam3_weights_download_2026-11-30_retry.log). 06_find_masks.py unchanged (sha256 fb6f475a500c486aeb882a6d66fc1a82fe45a05fa6acd0b931e98a6adbcffe36).
30 Nov 2026: contact-sheet fix only (no change to gaps or analysis): 07_score_edits.py lines 155-160 and 240, contact-sheet picks keyed by (ann_id, cue) instead of ann_id, so an annotation picked for one cue no longer also gets sheets for its other cues (smoke had 19/26/18 sheets per variant for colour/content/face instead of 15). sha256 8fd34bd7a48da68642cb0cfc2a5104ab14cdbb74813ab1e78f29239d684d1de2 -> d76c4e0070e4dbd0d69fca8137f0e813cb4a48bbe9cb96eadc770d73ac734992; smoke gaps.csv identical before and after. Checkpoint B (smoke) run with 05 skipped: results/probe_metrics_limit300.csv and the _limit300 probes/features reused unchanged (sha256 verified). 08_statistics.py unchanged.
1 Dec 2026: method change before the full run, motivated by feasibility (not by gap results): content controls fall back to area-matched blob regions in the uncited image (mode area_matched_blobs) when no position-matched shape shift exists; in the smoke run 29 of 44 usable content masks had no shape-shift control. 08_statistics.py unchanged; S4 excludes these rows. common.py sha256 87433d19cbfa96a5bcbaa3d65964693def9fd411124524b04281791f91c7ed3 -> e8885226723fd30dc32a727a32f2ffc7e85ce1a342168fd88c0574b41f8b5b8c; 07_score_edits.py sha256 d76c4e0070e4dbd0d69fca8137f0e813cb4a48bbe9cb96eadc770d73ac734992 (after the 30 Nov contact-sheet fix; 8fd34bd7a48da68642cb0cfc2a5104ab14cdbb74813ab1e78f29239d684d1de2 at the last commit) -> 4ccee0ee5c08ed51d77966541b41de1ce7f997d563d79e40862ed0d476ef766b (docstring only in this step). Smoke re-run: 43 of 44 usable content masks now have controls (13 matched, 2 relaxed_position, 28 area_matched_blobs, 1 insufficient); previous smoke gaps kept in results/gaps_limit20_prefallback/ and results/contact_sheets/smoke_prefallback/.
1 Dec 2026: full run of 06 and 07 completed (code commit db0c672639176701da458aebd6062411965b0692); outputs checksummed in results/CHECKSUMS_full.txt (sha256 b63e28918ec3229b2ec97875b7f3b614b47778aaf297e710888fb9ddb1f6e580; 5,901 files: results/masks/, results/gaps/ incl. parts/, masks_index.csv, masks_summary.json); gap results not inspected before the quality check, except that two face-word subset rows of the gap summary (clip_l14 and siglip2, face/blur) were accidentally displayed to the AI assistant when it read the last lines of logs/full_run_make.log after the run; they were not used for any decision, and no other gap values were viewed. 06: 13 min 43 s, 07: 60 min 6 s; logs/06_full.log, logs/07_full.log, logs/full_run_times.log.
1 Dec 2026: frozen analysis (08, sha256 3763e9414521ff9e13d76b8575289b7ec3425645201e0f8152d157e5cc155772) run on the full gaps; outputs checksummed in results/CHECKSUMS_stats.txt (sha256 e024046ecd94c8171589e3300b49c0aefb0fded27812ee1aa0d87b5a94d82e31). Quality check of contact sheets done by the first author AFTER the statistics were run: 20 random sheets per cue (seed 20261201), qa/qa_sheets.csv (sha256 973d74dd1b53585f1487756c1a251109a9bebcbfd932d5ea5994182fd89ae7ed); tally colour 20/0/0, content 10/4/6, face 19/0/1 (OK/WRONG/UNSURE). Verdict capitalization was normalized; duplicated content sheet path for n=23 (blur_218) was counted once.
2 Dec 2026, correction: the earlier 2 Dec QA line was edited in place by an agent, which is against the append-only rule. Record of both passes: first pass (qa_sheets.csv sha256 61371487f8ea9365c87dfc3818f58b4e8aed0a59278cbd4d974ac19670f535ff) tally colour 20/0/0, content 3/5/12, face 14/0/6 (OK/WRONG/UNSURE), no notes; second pass after the first author re-checked the same 60 sheets and added notes (sha256 973d74dd1b53585f1487756c1a251109a9bebcbfd932d5ea5994182fd89ae7ed): colour 20/0/0, content 10/4/6, face 19/0/1. WRONG content notes: wrong person or instance blurred (3), named object only partly covered (1). QA done after the statistics were run.
2 Dec 2026: content mask QA with outlined views (red = cited mask, blue = first control), done by the first author after the statistics were run, in a local review app showing no gap values or model output: 50 content rows (20 from qa_sheets.csv + 30 random, seed 20261202). Red on named object: YES 38, PARTLY 10, NO 2, CANT_FIND 0 (YES+PARTLY 96.0% [95% CI 86.5-98.9]); blue on named object: YES 8, NO 42. qa/qa_content_v2.csv sha256 020f8cecffc81c2511cf21e9fe44747819bd485655e4924b6e0dd6b7060d58f1.
2 Dec 2026, clarification of the QA record: (a) the 'earlier 2 Dec QA line' in the previous correction is the line beginning '1 Dec 2026: frozen analysis...', which was edited in place; (b) qa/qa_sheets.csv existed in at least four versions (from VS Code local history and the assistant's session log): 61371487... (1 Dec 22:28 UTC, first pass, no notes), 1a65d6ea... (1 Dec 22:52, start of the re-check: note on row 22, first row-23 entry changed to OK), be5744f6... (2 Dec about 00:10, Claude Code deleted the second row-23 entry and wrote a note on row 23; overwritten at 00:26; reconstructed, not an original file) and 973d74dd... (2 Dec 00:26, second pass); (c) both passes judged the same small contact sheets, not the outlined QA views; (d) row 23 appears twice in every version except be5744f6... and is counted once; (e) two AI assistants (Claude Code and Copilot) edited the project concurrently on 1-2 Dec; from 2 Dec only Claude Code is used. Snapshots in _archive/qa_snapshots_2026-12-02/.
2 Dec 2026: of 50 content QA rows, 8 (all area_matched_blobs) had the first control (blue; 1 of the 5 controls averaged into the gap) on the same kind of object as the cited one (other snow, people, trees outside the mask); this may bias those gaps toward zero. Only the first control was checked. Reported as a limitation.
2 Dec 2026: exploratory, post-hoc colour-specificity analysis (scripts/09_colour_specificity.py sha256 3ddd4af528c5fa3aaf52d261254974f9d60126ba5cb0b9636e8ca104ceb2a1aa), defined after the frozen results; outputs in results/exploratory/ (sha256 e691b888ef186d560146c2f1d0fcc7692db67a79b472f554efb98f5909e9af8b, CHECKSUMS_exploratory.txt). Caveat: colour edits are per artwork and the probes see only the image, so g depends only on artwork and emotion; the citing vs non-citing contrast measures whether emotions chosen by colour-citing viewers are more colour-sensitive for the model. Edits reproduce results/gaps/gaps.csv (20-annotation check, max |diff| 3e-8); gaps.csv and results/stats/ unchanged.
