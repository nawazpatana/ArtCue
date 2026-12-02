---
title: "Do Artwork Emotion Models Rely on the Cues Viewers Cite?"
author:
  - "[AUTHORS DECIDE: Nawazish Hussain, affiliation, email]"
  - "[AUTHORS DECIDE: Prof. Lu Shih-Yun, affiliation, email]"
  - "[AUTHORS DECIDE: corresponding author]"
bibliography: references.bib
link-citations: true
---

<!-- Source file. Numbers are placeholders filled from the study's result files by tools/build_manuscript.py;
     edit main.src.md, not main.md. [CONFIRM: if TIIS review is double-blind, remove the author block before submission.] -->

# Abstract

Emotion models for visual art are evaluated on whether they predict the emotion a viewer reports, not on whether they respond to the reasons the viewer gives. We test whether they do. Using a subset of ArtEmis in which each viewer chose an emotion and explained it, we tagged the cue each explanation cites (colour or light, depicted content, or a face or figure) with a local large language model validated against two human annotators (macro F1 {{llmsum.macro_f1_analysed_cues|f3}} on held-out items). For each test annotation we removed the cited cue from the image, by desaturation or by blurring a segmentation mask of the cited object or face, and compared the drop in a linear emotion probe's probability for the viewer's emotion with the drop after an equally large edit of an uncited cue. Across {{pg.clip_b32.colour.n_annotations|i}} colour, {{pg.clip_b32.content.n_annotations|i}} content and {{pg.clip_b32.face.n_annotations|i}} face annotations and three frozen encoders (CLIP ViT-B/32, CLIP ViT-L/14, SigLIP 2), removing the cited object or face lowered the probability more than removing a matched uncited region in all three encoders, so models rely on the cues viewers cite. Contrary to our hypothesis that colour matters least, both CLIP models relied most on cited colour; the predicted ordering held only for SigLIP 2. Adjusted for edit size, colour fell below content in all three encoders. An exploratory analysis shows that colour reliance is larger for viewers who cite colour, mostly because of the emotions they report. The study provides a reusable test of whether emotion models align with viewers' stated reasons.

**Keywords:** affective computing; visual art; emotion recognition; explainability; vision-language models; counterfactual image editing

[CONFIRM: TIIS abstract word limit and number of keywords.]

# 1 Introduction

Datasets of emotional responses to art, such as ArtEmis [@achlioptas2021artemis], pair each emotion label with the viewer's own explanation of why the painting made them feel that way: *the dark colours*, *the boat in the storm*, *her face*. Emotion models trained on these data are judged by whether they predict the label. Whether they respond to the reasons viewers give is rarely tested. When a model's prediction is accompanied by an explanation, or a heat map is offered as evidence of what the model attends to, the link between that explanation and the image evidence the model actually uses is usually assumed rather than measured [@fong2017meaningful; @petsiuk2018rise].

This matters beyond interpretability. Emotion classifiers are increasingly used as judges, for example to score whether an affective image edit achieved its target emotion [@guo2026iecla]. A judge that responds to colour when viewers point to a face, or the reverse, will reward edits that viewers would not recognise as emotionally relevant.

We ask a direct question: **do artwork emotion models rely on the cues viewers cite?** We operationalise reliance as a counterfactual contrast. For an annotation whose explanation cites a cue, we remove that cue from the image and measure how much a model's probability for the viewer's emotion falls, compared with removing an equally large part of the image that the viewer did not cite. We test three pre-specified hypotheses:

- **H1 (alignment):** for content and face cues, removing the cited cue lowers the probability of the viewer's emotion more than removing a matched uncited cue.
- **H2 (asymmetry):** the colour gap is smaller than the content and face gaps, because encoders trained mostly on photographs rely on objects.
- **H3 (generality):** the H2 asymmetry appears in all three encoders.

Our contributions are threefold:

1. **A cue-reliance test grounded in viewers' stated reasons.** Cue-targeted edits are compared with matched controls, perceptually matched for colour and area-matched for regions, so the test measures alignment with each viewer's reason rather than sensitivity to editing in general.
2. **A validated cue-tagging pipeline.** A codebook for the cues viewers cite, two-annotator reliability, and a local large language model tagger evaluated on held-out items, including a robustness check against the assisted adjudication.
3. **Evidence across three encoders.** Models rely on cited content and faces in all three encoders; the expected weakness on colour does not hold for CLIP, and the ordering of cues depends on whether gaps are compared per edit as applied or at equal edit size.

[CONFIRM: the three contributions should match the wording of the project brief, which is not in the repository.]

Section 2 reviews related work. Section 3 describes data, annotation, tagging, probes, edits and the analysis plan. Section 4 reports the results, Section 5 discusses them, Section 6 lists limitations and Section 7 concludes.

# 2 Related work

**Artwork emotion datasets.** ArtEmis collects, for WikiArt paintings, a viewer's choice among nine emotion categories together with a free-text explanation [@achlioptas2021artemis]. WikiArt Emotions annotates emotions evoked by art [@mohammad2018wikiart], and ArtELingo extends emotion annotation of WikiArt across languages and cultures [@mohamed2022artelingo]. These resources make it possible to train emotion models for art; the explanations in ArtEmis also make it possible to ask what the viewers responded to, which is the resource we use here.

**Localising emotional stimuli.** APOLO is a benchmark of pixel-level annotations of the image regions that evoke emotions in artworks, introduced with an emotional stimuli detection task [@chen2024apolo]. EmoSEM segments and explains emotion stimuli in visual art [@zhang2025emosem]. These works ask *where* in the image an emotion comes from; we use segmentation as a tool and ask whether a model's prediction *depends* on the region a particular viewer cited.

**Attribute-grounded reasoning.** Attribute-grounded selective reasoning (AGSR) grounds multimodal large language models' artwork emotion judgements in visual attributes [@zhang2026agsr]. Such approaches produce explanations; our test is complementary, measuring whether a model's output changes when the cited attribute is removed.

**Counterfactual and explanation faithfulness.** Perturbation-based explanation methods estimate the importance of image regions by masking or blurring them and observing the change in a model's output, for example meaningful perturbation [@fong2017meaningful] and RISE [@petsiuk2018rise]. EDCT [CITATION NEEDED: EDCT, emotion counterfactual method named in the project brief] and IECLA [@guo2026iecla] bring counterfactual and contribution analyses to emotion and affective image editing; our controls follow IECLA's reference-intervention design. Unlike saliency methods, which search for the regions that matter to the model, we fix the region in advance from the viewer's explanation and test it against matched alternatives.

**Colour and emotion in art.** FeelingBlue studies the emotional connotation of colour in context [@ananthram2023feelingblue]. Widhoelzl and Takmaz [CITATION NEEDED: Widhoelzl & Takmaz, colour and emotion in art with vision-language models] and Padó and Thomas, who study artwork interpretation with vision-language models with a focus on emotions and emotion symbols [@pado2025artwork], examine how such models handle affective aspects of art. These studies motivate treating colour as a separate cue from depicted content.

**Gap.** To our knowledge no prior work tests whether artwork emotion models rely on the specific cue each viewer cites, using cue-targeted edits against matched controls; we found no directly matching study in the sources searched.

# 3 Method

## 3.1 Data

We use a {{clean.artworks|i}}-artwork subset of ArtEmis [@achlioptas2021artemis] [CONFIRM VERSION: ArtEmis v1.0 is assumed for this subset], in which each viewer chose one of nine emotions for a WikiArt painting and wrote an explanation of why. The subset holds {{clean.input_rows|i}} annotations (median {{d.median_per_artwork|i}} per artwork) and is split by artwork into {{probe.clip_b32.train.n_artworks|i}} training, {{probe.clip_b32.val.n_artworks|i}} validation and {{probe.clip_b32.test.n_artworks|i}} test artworks, so no painting appears in two splits.

Cleaning was applied before any modelling. Every image was checked to open, and none was dropped. Near-duplicate paintings were found with a difference hash [CITATION NEEDED: difference hash (dHash) method] (Hamming distance ≤ {{lit:2|data/processed/cleaning_report.json|settings.dup_hamming|"dup_hamming": 2}}) and kept within one split. Near black-and-white artworks were flagged with the Hasler–Süsstrunk colourfulness score [@hasler2003colorfulness] (< {{lit:15|data/processed/cleaning_report.json|settings.bw_colourfulness|"bw_colourfulness": 15.0}}; sensitivity thresholds {{lit:10 and 20|docs/ArtCue paper Method sections (draft).pdf|3.1 item 3|sensitivity thresholds 10 and 20}}); this flags {{clean.artworks_near_black_and_white|i}} artworks, which are excluded from the colour analysis only. Explanations that were empty, shorter than {{lit:three|data/processed/cleaning_report.json|settings.min_words|"min_words": 3}} words or not in English were removed. Annotations labelled "something else" are kept for training but excluded from the cue analysis, because they name no emotion to test. The entropy of each artwork's emotion distribution was computed as a control variable.

After cleaning, {{clean.annotations_kept|i}} annotations remain. The test split holds {{clean.kept_by_split.test|i}} annotations, of which {{d.n_test_cue|i}} enter the cue analysis. ArtEmis is licensed for non-commercial research; all data and images stayed on a local machine.

## 3.2 Human cue annotation

Two annotators independently tagged the same {{d.gold_n|i}} test explanations with the cue each viewer named as the reason for their emotion. Agreement was high for colour/light (κ = {{kap.COLOUR_LIGHT.kappa|f2}}) and substantial for content ({{kap.CONTENT.kappa|f2}}) and face/body ({{kap.FACE_BODY.kappa|f2}}).

**Codebook.** The codebook has five cue labels plus UNCLEAR and is multi-label: COLOUR_LIGHT (hue, brightness, contrast, light, shadow), CONTENT (a depicted object, place, animal, action or event), FACE_BODY (a figure's expression, gaze, posture or gesture), STYLE_FORM (brushwork, texture, composition, technique), BEYOND (something outside the image: a memory, another work, knowledge, the title or artist, personal taste, a simile about the whole painting) and UNCLEAR (no codable reason; always alone). Edge-case rules fix recurring decisions, for example that the colour of a named object counts as both COLOUR_LIGHT and CONTENT. For CONTENT and FACE_BODY the annotator also copies the cited noun phrase, which later serves as the text prompt for segmentation; a figure referred to only by a pronoun is written as a plain figure word (man, woman, people), and "empty" marks a cue with no nameable object.

**Sample and procedure.** We drew {{d.gold_n|i}} test explanations stratified by emotion (at least {{lit:15|docs/ArtCue paper Method sections (draft).pdf|3.2 Sample and procedure|at least 15\s+per emotion}} per emotion; "something else" excluded). Both annotators tagged all items in a web application that showed only the viewer's emotion and explanation, never the painting or any model output. The first {{lit:30|docs/ArtCue paper Method sections (draft).pdf|3.2 Sample and procedure|first 30 items were a pilot}} items were a pilot used to refine the codebook; the remaining {{lit:270|data/annotation/frozen/kappa_reported.csv|subset=main_all, col n|main_all,270}} form the main pass.

**Agreement.** Table 1 gives Cohen's κ [@cohen1960kappa] per label on the main pass (n = {{lit:270|data/annotation/frozen/kappa_reported.csv|subset=main_all, col n|main_all,270}}), computed on the annotators' original, independent labels. Agreement on BEYOND was moderate: the annotators differed mainly on whether interpretations of depicted content count as references outside the image. This rule was clarified and the cases resolved during adjudication. BEYOND items receive no image edit, so the label mainly affects which annotations enter the content group, which the LLM evaluation below accounts for. UNCLEAR was too rare for a stable κ (about {{kap.UNCLEAR.count_A|i}} items per annotator), so we report counts only.

Table: Table 1. Inter-annotator agreement on the main pass (n = {{lit:270|data/annotation/frozen/kappa_reported.csv|subset=main_all, col n|main_all,270}}).

| Label | Agreement (%) | Cohen's κ |
|---|---|---|
| COLOUR_LIGHT | {{kap.COLOUR_LIGHT.percent_agree|x1}} | {{kap.COLOUR_LIGHT.kappa|f3}} |
| CONTENT | {{kap.CONTENT.percent_agree|x1}} | {{kap.CONTENT.kappa|f3}} |
| FACE_BODY | {{kap.FACE_BODY.percent_agree|x1}} | {{kap.FACE_BODY.kappa|f3}} |
| STYLE_FORM | {{kap.STYLE_FORM.percent_agree|x1}} | {{kap.STYLE_FORM.kappa|f3}} |
| BEYOND | {{kap.BEYOND.percent_agree|x1}} | {{kap.BEYOND.kappa|f3}} |
| UNCLEAR | {{kap.UNCLEAR.percent_agree|x1}} | {{kap.UNCLEAR.kappa|f3}} |

**Adjudication.** Disagreements were resolved by the two annotators in an adjudication tool that could optionally display label suggestions from a general-purpose AI assistant (not the tagging model); final labels are the annotators' decisions. Before adjudication, the BEYOND and UNCLEAR rules were clarified and both annotators revised their sheets without blinding; these revisions count as adjudication, not reliability. The result is one gold label set for all items. Section 3.3 shows that this assistance did not inflate the LLM evaluation.

## 3.3 LLM cue tagging and validation

A local large language model (LLM) tagged the cues in all {{d.n_test_cue|i}} test explanations, and on {{llmsum.n_items|i}} held-out items it matched the human gold labels with macro F1 = {{llmsum.macro_f1_analysed_cues|f3}} over the three analysed cues.

**Tagging.** Qwen3-8B [@yang2025qwen3] (Hugging Face transformers, thinking mode off, batch size {{lit:16|data/annotation/PROMPT_FROZEN.txt|line 5|--batch 16}}) received the codebook and {{lit:11|docs/ArtCue paper Method sections (draft).pdf|3.3 Tagging|11 worked examples}} worked examples as its instructions and returned the six labels plus the cited noun phrase as JSON. The prompt was developed on {{lit:50|data/annotation/PROMPT_FROZEN.txt|prompt development items|the 50-row test}} of the {{d.gold_n|i}} human-tagged items and frozen before any human labels were seen; the remaining {{llmsum.n_items|i}} items serve as a held-out test. Outputs varied slightly with batch size ({{lit:4 of 300|data/annotation/PROMPT_FROZEN.txt|batch size note|4 of 300 items}} items differed between batch sizes {{lit:16|data/annotation/PROMPT_FROZEN.txt|batch size note|--batch 16}} and {{lit:32|data/annotation/PROMPT_FROZEN.txt|batch size note|--batch 32}}), so the batch size is part of the frozen setting. All outputs parsed. On the test split the LLM tagged {{d.tag_COLOUR_LIGHT|i}} annotations COLOUR_LIGHT, {{d.tag_CONTENT|i}} CONTENT and {{d.tag_FACE_BODY|i}} FACE_BODY.

**Held-out accuracy.** Table 2 reports agreement with gold on the {{llmsum.n_items|i}} held-out items. For colour/light the LLM agrees with gold almost as closely as the two annotators agreed with each other (κ {{llm.COLOUR_LIGHT.kappa|f3}} vs {{kap.COLOUR_LIGHT.kappa|f3}}). CONTENT κ is lower than its F1 because CONTENT is present on most items. BEYOND agreement depends on the reference: F1 is {{rob.BEYOND.f1_full|f3}} against the gold labels on all {{llmsum.n_items|i}} held-out items and {{rob.BEYOND.f1_indep|f3}} on the {{rob.BEYOND.n_indep|i}} items on which the annotators had agreed independently; BEYOND is not used in the analysis.

Table: Table 2. LLM tags against human gold on held-out items (n = {{llmsum.n_items|i}}).

| Label | Precision | Recall | F1 | Cohen's κ |
|---|---|---|---|---|
| COLOUR_LIGHT | {{llm.COLOUR_LIGHT.precision|f3}} | {{llm.COLOUR_LIGHT.recall|f3}} | {{llm.COLOUR_LIGHT.f1|f3}} | {{llm.COLOUR_LIGHT.kappa|f3}} |
| CONTENT | {{llm.CONTENT.precision|f3}} | {{llm.CONTENT.recall|f3}} | {{llm.CONTENT.f1|f3}} | {{llm.CONTENT.kappa|f3}} |
| FACE_BODY | {{llm.FACE_BODY.precision|f3}} | {{llm.FACE_BODY.recall|f3}} | {{llm.FACE_BODY.f1|f3}} | {{llm.FACE_BODY.kappa|f3}} |
| STYLE_FORM | {{llm.STYLE_FORM.precision|f3}} | {{llm.STYLE_FORM.recall|f3}} | {{llm.STYLE_FORM.f1|f3}} | {{llm.STYLE_FORM.kappa|f3}} |
| BEYOND | {{llm.BEYOND.precision|f3}} | {{llm.BEYOND.recall|f3}} | {{llm.BEYOND.f1|f3}} | {{llm.BEYOND.kappa|f3}} |
| UNCLEAR | {{llm.UNCLEAR.precision|f3}} | {{llm.UNCLEAR.recall|f3}} | {{llm.UNCLEAR.f1|f3}} | {{llm.UNCLEAR.kappa|f3}} |

**Noun phrases.** On the {{llmsum.noun_phrase.n|i}} held-out items whose gold has CONTENT or FACE_BODY, the LLM's noun phrase shared at least one object with an annotator's phrase in {{llmsum.noun_phrase.overlap_rate|p1}}% of cases (exact set match {{llmsum.noun_phrase.exact_rate|p1}}%). Phrases were compared after normalising case, separators, order, leading articles and pronouns, and counted as matching if they matched either annotator.

**Face/body over-prediction.** The LLM tagged FACE_BODY on {{llm.FACE_BODY.llm_prevalence|p1}}% of held-out items against {{llm.FACE_BODY.gold_prevalence|p1}}% in gold (precision {{llm.FACE_BODY.precision|f3}}). The face group therefore includes annotations that cite no face. As a post-hoc sensitivity check, defined before any gap was computed, we also analyse the subset whose explanation contains an explicit face word ({{d.n_face_words|i}} words such as face, eyes, smile, frown, gaze, mouth). On the held-out items this subset has FACE_BODY precision {{d.fw_prec|f3}} and recall {{d.fw_rec|f3}}; it covers {{d.face_word_tagged|i}} of the {{d.tag_FACE_BODY|i}} face-tagged test annotations.

**Robustness to AI-assisted adjudication.** Rescoring the LLM only on items where the two annotators had agreed independently before adjudication gives macro F1 = {{rob.MACRO_F1_colour_content_face.f1_indep|f3}} for colour, content and face ({{rob.MACRO_F1_colour_content_face.f1_full|f3}} on all {{llmsum.n_items|i}}), so the assisted adjudication did not inflate the result.

## 3.4 Emotion probes

Linear probes on three frozen image encoders predict the dominant emotion of a test artwork with tie-aware accuracy {{min.pe.acc_tie_aware|f2}}–{{max.pe.acc_tie_aware|f2}}, against {{pe.prior_baseline.acc_tie_aware|f2}} for a prior baseline; they are diagnostic instruments for measuring cue reliance, not competitive emotion classifiers.

**Encoders.** We use CLIP ViT-B/32 and CLIP ViT-L/14 ({{lit:224|src/artcue/common.py|line 39|224 px}} px) [@radford2021clip] and SigLIP 2 so400m/14 at {{lit:384|src/artcue/common.py|line 40|siglip2-so400m-patch14-384}} px [@tschannen2025siglip2], all frozen and run in half precision. Each image is resized so its longest side is {{lit:512|docs/ArtCue paper Method sections (draft).pdf|3.4 Encoders|longest side is 512 px}} px and padded to a square with a neutral colour before the encoder's own preprocessing, so that no part of the painting is cropped. The same preparation is used for every edited image in Section 3.5. Image features are L2-normalised.

**Training.** For each artwork, the target is the distribution of its viewers' nine emotion choices. One linear layer per encoder is trained on the {{probe.clip_b32.train.n_artworks|i}} training artworks with soft cross-entropy (AdamW, learning rate {{lit:10^−3^|scripts/05_train_probes.py|line 65|lr=1e-3}}, batch {{lit:512|scripts/05_train_probes.py|line 71|range\(0, len\(perm\), 512\)}}, early stopping on validation loss with patience {{lit:15|scripts/05_train_probes.py|line 85|bad >= 15}}). Weight decay was selected on the validation split; validation loss was insensitive to it (differences < {{lit:10^−3^|logs/05_full.log|lines 21-69 (val soft-CE per weight decay)|wd=0\.1: val soft-CE 1\.8026}}). The probes did not overfit: training accuracy was {{min.train_val_gap.x|x0}}–{{max.train_val_gap.x|x0}} points above validation accuracy.

**Test results.** A quarter of test artworks ({{pe.clip_b32.n_tied|i}} of {{pe.clip_b32.n_test_artworks|i}}) have a tie for the most frequent emotion, so we count a prediction as correct if it matches any emotion tied for first (Table 3).

Table: Table 3. Probe results on the {{pe.clip_b32.n_test_artworks|i}} test artworks.

| Model | Tie-aware accuracy | Accuracy, untied artworks (n = {{pe.clip_b32.n_untied|i}}) | Macro F1 | Soft cross-entropy |
|---|---|---|---|---|
| Prior baseline | {{pe.prior_baseline.acc_tie_aware|f3}} | {{pe.prior_baseline.acc_untied|f3}} | {{probe.prior_baseline.test.macro_f1|f3}} | {{probe.prior_baseline.test.soft_ce|f3}} |
| CLIP ViT-B/32 | {{pe.clip_b32.acc_tie_aware|f3}} | {{pe.clip_b32.acc_untied|f3}} | {{probe.clip_b32.test.macro_f1|f3}} | {{probe.clip_b32.test.soft_ce|f3}} |
| CLIP ViT-L/14 | {{pe.clip_l14.acc_tie_aware|f3}} | {{pe.clip_l14.acc_untied|f3}} | {{probe.clip_l14.test.macro_f1|f3}} | {{probe.clip_l14.test.soft_ce|f3}} |
| SigLIP 2 | {{pe.siglip2.acc_tie_aware|f3}} | {{pe.siglip2.acc_untied|f3}} | {{probe.siglip2.test.macro_f1|f3}} | {{probe.siglip2.test.soft_ce|f3}} |

Strict accuracy, breaking ties by the canonical emotion order, is {{probe.clip_b32.test.accuracy|f3}}, {{probe.clip_l14.test.accuracy|f3}} and {{probe.siglip2.test.accuracy|f3}} for the three encoders (prior {{probe.prior_baseline.test.accuracy|f3}}). Macro F1 is low because rare emotions such as anger and disgust are seldom predicted.

**Context.** Viewer responses are highly subjective: a single viewer's emotion matched the plurality of the other viewers of the same artwork only {{loo.tie_aware.mean_over_annotations|p1}}% of the time (tie-aware, {{loo.n_annotations|i}} test annotations). This figure is not a ceiling for the probes, which are scored against the plurality of all viewers, but it shows how much of the target is disagreement rather than signal. The tie-aware and human reference figures were computed after the analysis plan was frozen and are reported for context only.

## 3.5 Cue-targeted edits and matched controls

For each test annotation we remove the cue the viewer cited and, as a control, a comparable cue they did not cite, following the reference-intervention design of IECLA [@guo2026iecla]. All edits are applied to the {{lit:512|docs/ArtCue paper Method sections (draft).pdf|3.5|512-px working image}}-px working image before padding.

**Cue groups.** Group membership comes from the frozen LLM tags (Section 3.3); an annotation citing several cues enters several groups. *Colour*: tagged COLOUR_LIGHT, artwork not near black-and-white. *Content*: tagged CONTENT, with a usable mask of the cited noun phrase. *Face*: tagged FACE_BODY, with a usable face mask.

**Colour edits.** The main edit is luminance-preserving desaturation: the CIELAB chroma channels (a\*, b\*) are set to zero, which keeps lightness L\* (maximum change {{lit:0.24|docs/ArtCue paper Method sections (draft).pdf|3.5 Colour edits|maximum change 0\.24}} in a test image [CONFIRM: no results file records the maximum L\* change; source is the draft only]). A second variant rotates hue by {{lit:180°|docs/ArtCue paper Method sections (draft).pdf|3.5 Colour edits|rotates hue by 180°}} in the a\*–b\* plane, keeping lightness and chroma. Controls change properties the colour/light label does not cover: a global Gaussian blur and additive Gaussian noise, each tuned by binary search to the same perceptual distance from the original as the cited edit (LPIPS, AlexNet) [@zhang2018lpips]. A control more than {{lit:20%|scripts/07_score_edits.py|line 191 (ctrl_matched)|<= 0\.2 \* d}} off that distance is flagged and excluded from the primary analysis. Brightness was not used as a control, because brightness is itself part of the colour/light cue.

**Masks.** SAM 3 [@carion2025sam3] segments each item of the cited noun phrase by text prompt (instances with score ≥ {{lit:0.5|src/artcue/common.py|line 56|SAM_SCORE_MIN = 0\.5}}, union over items); faces are segmented with the prompt "face". If the noun phrase names something SAM 3 finds, only faces lying at least half inside it are used; otherwise all faces in the painting are used, and the mode is recorded. A mask is usable if it covers {{lit:0.2|src/artcue/common.py|line 51|MASK_MIN_AREA = 0\.002}}–{{lit:50%|docs/ArtCue paper Method sections (draft).pdf|3.5 Masks|0\.2–50% of the image}} of the image; larger masks leave no room for an area-matched control.

**Content and face edits.** The main edit is a strong Gaussian blur (σ = {{lit:4%|src/artcue/common.py|line 49|BLUR_SIGMA_FRAC = 0\.04}} of the longest side) inside the feathered mask; the second variant fills the mask with the image's mean colour.

**Region controls.** Each cited mask is paired with up to {{lit:five|src/artcue/common.py|line 53|N_REGION_CONTROLS = 5}} controls: the same mask shape moved to other positions, so area is matched exactly. A control may overlap the cited region by at most {{lit:10%|src/artcue/common.py|line 54|CONTROL_MAX_OVERLAP = 0\.10}} of its area and must lie at a similar distance from the image centre (within {{lit:0.20|src/artcue/common.py|line 55|CONTROL_POS_TOL = 0\.20}} of the normalised distance). For face cues, controls also avoid every other face in the painting. If fewer than two such positions exist, the position rule is relaxed; if no shifted copy fits, the controls are area-matched blob regions in the uncited part of the image (a feasibility change made before the full run). Each row records which rule applied. The control receives the same edit as the cited region.

**Visual checks.** Random edits were inspected on contact sheets showing the original, the cited edit and one control ({{lit:20 random sheets per cue|data/annotation/frozen/PROVENANCE.md|line 154|20 random sheets per cue}}) [CONFIRM: the draft says "about 100 randomly chosen edits per type"; the provenance record shows {{lit:20 per cue|data/annotation/frozen/PROVENANCE.md|line 154|20 random sheets per cue}}]; see Section 4.1.

## 3.6 Cue-reliance gap and statistical analysis

The cue-reliance gap measures how much more a probe's probability for the viewer's emotion falls when the cited cue is removed than when a matched uncited cue is removed; a positive gap means the model relies on the cue the viewer named. The analysis plan was fixed in code and logged before any gap was computed.

For annotation *i* with emotion *e*, original image *x*, cited edit $x_c$ and controls $x_k$ ($k = 1, \dots, K$), the gap $G_i$ is

$$G_i = \left[p(e \mid x) - p(e \mid x_c)\right] - \frac{1}{K}\sum_{k=1}^{K}\left[p(e \mid x) - p(e \mid x_k)\right] = \frac{1}{K}\sum_{k=1}^{K} p(e \mid x_k) - p(e \mid x_c)$$

The gap tests alignment with each viewer's stated reason, not the psychological cause of their emotion. The hypotheses H1–H3 are stated in Section 1. The main claim is refuted if the colour gap is at least as large as the content gap with a confidence interval excluding zero, or if no cue type shows a gap above zero. Either outcome is reported.

**Primary analysis.** The main variants are desaturation for colour and blur for content and face; colour annotations with a flagged control are excluded. For each encoder and cue we report the mean gap with a 95% percentile confidence interval from a cluster bootstrap over artworks ({{counts.bootstrap|i}} resamples), the median, and the share of positive gaps. H2 is tested on the differences colour − content and colour − face, resampling artworks jointly so that all cues come from the same resampled set. A linear mixed-effects model per encoder [@seabold2010statsmodels],

gap ~ cue + emotion entropy + standardised LPIPS of the cited edit + emotion + (1 | artwork),

tests the cue differences while controlling for viewer disagreement and edit size.

**Sensitivity analyses.** S1: second edit variants (hue rotation for colour, mean fill for content and face). S2: face cue restricted to explanations with an explicit face word (post hoc; Section 3.3). S3: face masks restricted to faces inside the cited figure. S4: region controls restricted to position-matched placements. S5: colour gaps per control type (blur, noise), and with flagged controls included. S6: annotations that are in only one of the content and face groups.

Analysis code is versioned with git, and all data files and analysis scripts are recorded with SHA-256 checksums in a provenance log.

# 4 Results

## 4.1 Analysed groups and edit quality

The primary analysis covers {{mm.clip_b32.n|i}} annotations from {{mm.clip_b32.n_artworks|i}} test artworks: {{pg.clip_b32.colour.n_annotations|i}} in the colour group, {{pg.clip_b32.content.n_annotations|i}} in the content group and {{pg.clip_b32.face.n_annotations|i}} in the face group (Table 4). The content group is restricted to cues that SAM 3 can localise; annotations whose noun phrase names no localisable object, for example "scene" or "life", drop out.

Table: Table 4. From LLM tags to analysed annotations.

| Cue | LLM-tagged | Usable mask | With controls (analysed) | Main losses |
|---|---|---|---|---|
| Colour | {{d.tag_COLOUR_LIGHT|i}} | n/a | {{pg.clip_b32.colour.n_annotations|i}} | near black-and-white artworks ({{d.colour_nearbw|i}}); unmatched controls ({{counts.excluded_ctrl_matched_false_main.clip_b32~colour|i}}) |
| Content | {{msum.content.annotations|i}} | {{msum.content.usable|i}} | {{pg.clip_b32.content.n_annotations|i}} | object not found ({{msum.content.status.not_found|i}}), mask > {{lit:50%|docs/ArtCue paper Method sections (draft).pdf|3.5 Masks|0\.2–50% of the image}} of image ({{msum.content.status.too_large|i}}), no room for a control ({{counts.dropped_nan_gap.by_encoder_cue_variant.clip_b32~content~blur|i}}) |
| Face | {{msum.face.annotations|i}} | {{msum.face.usable|i}} | {{pg.clip_b32.face.n_annotations|i}} | no face found ({{msum.face.status.not_found|i}}), face too small ({{msum.face.status.too_small|i}}), no room for a control ({{counts.dropped_nan_gap.by_encoder_cue_variant.clip_b32~face~blur|i}}) |

**Controls.** Colour controls matched the cited edit's LPIPS closely (median relative difference {{d.lpips_rel_median|p2}}%); {{d.unmatched_all|i}} of {{d.colour_rows|i}} desaturation and hue-rotation rows ({{d.unmatched_desat|i}} desaturation, {{d.unmatched_huerot|i}} hue rotation) exceeded the {{lit:20%|scripts/07_score_edits.py|line 191 (ctrl_matched)|<= 0\.2 \* d}} limit, all because the blur could not reach the target, and are excluded. Among analysed content annotations, {{d.content_matched|i}} used position-matched controls, {{d.content_relaxed_position|i}} relaxed-position controls and {{d.content_area_matched_blobs|i}} area-matched blob controls. Face controls were position-matched in {{d.face_matched|i}} of {{pg.clip_b32.face.n_annotations|i}} annotations.

**Manual mask check.** After the statistics were run, the first author checked {{d.qa_n|i}} content edits ({{lit:20 from qa_sheets.csv + 30 random|data/annotation/frozen/PROVENANCE.md|line 156|20 from qa_sheets\.csv \+ 30 random}}) on images with the cited mask and the first control outlined, in a review tool that showed no gap values or model output. The cited mask covered the named object fully in {{d.qa_red_YES|i}} ({{d.qa_full_share|p0}}%) and at least partly in {{d.qa_any|i}} ({{d.qa_partly_share|p0}}%; 95% Wilson CI [@wilson1927probable] {{d.qa_wilson_lo|p0}}–{{d.qa_wilson_hi|p0}}%). Both misses involved multi-item noun phrases. In {{d.qa_blue_yes|i}} of the {{d.qa_n|i}} (all blob controls), the first control lay on the same kind of object as the cited one (for example other snow, people or trees outside the mask), which may bias those gaps towards zero. A separate check of {{lit:20|data/annotation/frozen/PROVENANCE.md|line 154|20 random sheets per cue}} face and {{lit:20|data/annotation/frozen/PROVENANCE.md|line 154|20 random sheets per cue}} colour edits on contact sheets found no clear errors (face: {{lit:19|data/annotation/frozen/PROVENANCE.md|line 154|face 19/0/1}} correct, {{lit:1|data/annotation/frozen/PROVENANCE.md|line 154|face 19/0/1}} unsure; colour: {{lit:20|data/annotation/frozen/PROVENANCE.md|line 154|colour 20/0/0}} correct).

## 4.2 Models rely on the cues viewers cite (H1)

In all three encoders, removing the object or face a viewer cited lowered the probe's probability for that viewer's emotion more than removing a matched uncited region, so H1 is supported (Table 5, Figure 1).

Table: Table 5. Primary cue-reliance gaps. Main variants: desaturation (colour) and blur (content, face). Gap = mean probability after the matched control edits minus probability after the cited edit; 95% CIs from an artwork-cluster bootstrap ({{counts.bootstrap|i}} resamples).

| Encoder | Cue | n | Artworks | Mean gap [95% CI] | Median | Share > 0 |
|---|---|---|---|---|---|---|
| CLIP ViT-B/32 | Colour | {{pg.clip_b32.colour.n_annotations|i}} | {{pg.clip_b32.colour.n_artworks|i}} | {{pg.clip_b32.colour.mean_gap|f3}} [{{pg.clip_b32.colour.ci_low|f3}}, {{pg.clip_b32.colour.ci_high|f3}}] | {{pg.clip_b32.colour.median_gap|f3}} | {{pg.clip_b32.colour.share_gap_pos|f2}} |
| CLIP ViT-B/32 | Content | {{pg.clip_b32.content.n_annotations|i}} | {{pg.clip_b32.content.n_artworks|i}} | {{pg.clip_b32.content.mean_gap|f3}} [{{pg.clip_b32.content.ci_low|f3}}, {{pg.clip_b32.content.ci_high|f3}}] | {{pg.clip_b32.content.median_gap|f3}} | {{pg.clip_b32.content.share_gap_pos|f2}} |
| CLIP ViT-B/32 | Face | {{pg.clip_b32.face.n_annotations|i}} | {{pg.clip_b32.face.n_artworks|i}} | {{pg.clip_b32.face.mean_gap|f3}} [{{pg.clip_b32.face.ci_low|f3}}, {{pg.clip_b32.face.ci_high|f3}}] | {{pg.clip_b32.face.median_gap|f3}} | {{pg.clip_b32.face.share_gap_pos|f2}} |
| CLIP ViT-L/14 | Colour | {{pg.clip_l14.colour.n_annotations|i}} | {{pg.clip_l14.colour.n_artworks|i}} | {{pg.clip_l14.colour.mean_gap|f3}} [{{pg.clip_l14.colour.ci_low|f3}}, {{pg.clip_l14.colour.ci_high|f3}}] | {{pg.clip_l14.colour.median_gap|f3}} | {{pg.clip_l14.colour.share_gap_pos|f2}} |
| CLIP ViT-L/14 | Content | {{pg.clip_l14.content.n_annotations|i}} | {{pg.clip_l14.content.n_artworks|i}} | {{pg.clip_l14.content.mean_gap|f3}} [{{pg.clip_l14.content.ci_low|f3}}, {{pg.clip_l14.content.ci_high|f3}}] | {{pg.clip_l14.content.median_gap|f3}} | {{pg.clip_l14.content.share_gap_pos|f2}} |
| CLIP ViT-L/14 | Face | {{pg.clip_l14.face.n_annotations|i}} | {{pg.clip_l14.face.n_artworks|i}} | {{pg.clip_l14.face.mean_gap|f3}} [{{pg.clip_l14.face.ci_low|f3}}, {{pg.clip_l14.face.ci_high|f3}}] | {{pg.clip_l14.face.median_gap|f3}} | {{pg.clip_l14.face.share_gap_pos|f2}} |
| SigLIP 2 | Colour | {{pg.siglip2.colour.n_annotations|i}} | {{pg.siglip2.colour.n_artworks|i}} | {{pg.siglip2.colour.mean_gap|f3}} [{{pg.siglip2.colour.ci_low|f3}}, {{pg.siglip2.colour.ci_high|f3}}] | {{pg.siglip2.colour.median_gap|f3}} | {{pg.siglip2.colour.share_gap_pos|f2}} |
| SigLIP 2 | Content | {{pg.siglip2.content.n_annotations|i}} | {{pg.siglip2.content.n_artworks|i}} | {{pg.siglip2.content.mean_gap|f3}} [{{pg.siglip2.content.ci_low|f3}}, {{pg.siglip2.content.ci_high|f3}}] | {{pg.siglip2.content.median_gap|f3}} | {{pg.siglip2.content.share_gap_pos|f2}} |
| SigLIP 2 | Face | {{pg.siglip2.face.n_annotations|i}} | {{pg.siglip2.face.n_artworks|i}} | {{pg.siglip2.face.mean_gap|f3}} [{{pg.siglip2.face.ci_low|f3}}, {{pg.siglip2.face.ci_high|f3}}] | {{pg.siglip2.face.median_gap|f3}} | {{pg.siglip2.face.share_gap_pos|f2}} |

![Figure 1. Mean cue-reliance gap per encoder and cue with 95% artwork-cluster bootstrap CIs (main variants).](figures/fig1_gaps_forest.png){#fig:gaps}

The gaps are small in absolute terms ({{min.pg.all.mean_gap|p1}} to {{max.pg.all.mean_gap|p1}} percentage points of probability) because the probes are uncertain about a subjective nine-way target, but every interval lies well above zero and the median gap is positive in all nine encoder–cue cells. Between {{min.pg.all.share_gap_pos|p0}}% and {{max.pg.all.share_gap_pos|p0}}% of annotations show a positive gap (Figure 2).

![Figure 2. Distribution of per-annotation gaps (main variants) per encoder and cue; diamonds mark means, bars medians.](figures/fig2_gap_distributions.png){#fig:dist}

## 4.3 Colour versus content and face (H2, H3)

Contrary to H2, both CLIP encoders relied more on cited colour than on cited content or faces, so the pre-specified refutation rule is met for CLIP ViT-B/32 and ViT-L/14; only SigLIP 2 showed the predicted ordering (H3: {{lit:1 of 3|results/stats/counts.json|H3|H2 holds in 1/3 encoders}} encoders; Table 6).

Table: Table 6. H2 differences from the artwork-cluster bootstrap, with artworks resampled jointly across cues.

| Encoder | Colour − content [95% CI] | Colour − face [95% CI] | H2 | Refutation rule |
|---|---|---|---|---|
| CLIP ViT-B/32 | {{h2.clip_b32.colour-content.diff|s3}} [{{h2.clip_b32.colour-content.ci_low|f3}}, {{h2.clip_b32.colour-content.ci_high|f3}}] | {{h2.clip_b32.colour-face.diff|s3}} [{{h2.clip_b32.colour-face.ci_low|f3}}, {{h2.clip_b32.colour-face.ci_high|f3}}] | not supported | met |
| CLIP ViT-L/14 | {{h2.clip_l14.colour-content.diff|s3}} [{{h2.clip_l14.colour-content.ci_low|f3}}, {{h2.clip_l14.colour-content.ci_high|f3}}] | {{h2.clip_l14.colour-face.diff|s3}} [{{h2.clip_l14.colour-face.ci_low|f3}}, {{h2.clip_l14.colour-face.ci_high|f3}}] | not supported | met |
| SigLIP 2 | {{h2.siglip2.colour-content.diff|s3}} [{{h2.siglip2.colour-content.ci_low|f3}}, {{h2.siglip2.colour-content.ci_high|f3}}] | {{h2.siglip2.colour-face.diff|s3}} [{{h2.siglip2.colour-face.ci_low|f3}}, {{h2.siglip2.colour-face.ci_high|f3}}] | supported | not met |

Adjusted for edit size, the ordering changes. The colour edit alters the whole image, whereas content and face edits are local, and larger edits produce larger gaps (LPIPS coefficient {{min.mmt.lpips|s3}} to {{max.mmt.lpips|s3}} per standard deviation). The pre-specified mixed-effects model, which controls for edit size, viewer disagreement (emotion entropy) and emotion, places colour below content in all three encoders, and face above content (Table 7).

Table: Table 7. Mixed-effects cue coefficients (reference: content). n = {{mm.clip_b32.n|i}} annotations from {{mm.clip_b32.n_artworks|i}} artworks per encoder; random intercept per artwork; all models converged.

| Encoder | Colour vs content [95% CI] | Face vs content [95% CI] |
|---|---|---|
| CLIP ViT-B/32 | {{mm.clip_b32.coef_colour_vs_content|s3}} [{{mm.clip_b32.ci_colour_vs_content.0|f3}}, {{mm.clip_b32.ci_colour_vs_content.1|f3}}] | {{mm.clip_b32.coef_face_vs_content|s3}} [{{mm.clip_b32.ci_face_vs_content.0|f3}}, {{mm.clip_b32.ci_face_vs_content.1|f3}}] |
| CLIP ViT-L/14 | {{mm.clip_l14.coef_colour_vs_content|s3}} [{{mm.clip_l14.ci_colour_vs_content.0|f3}}, {{mm.clip_l14.ci_colour_vs_content.1|f3}}] | {{mm.clip_l14.coef_face_vs_content|s3}} [{{mm.clip_l14.ci_face_vs_content.0|f3}}, {{mm.clip_l14.ci_face_vs_content.1|f3}}] |
| SigLIP 2 | {{mm.siglip2.coef_colour_vs_content|s3}} [{{mm.siglip2.ci_colour_vs_content.0|f3}}, {{mm.siglip2.ci_colour_vs_content.1|f3}}] | {{mm.siglip2.coef_face_vs_content|s3}} [{{mm.siglip2.ci_face_vs_content.0|f3}}, {{mm.siglip2.ci_face_vs_content.1|f3}}] |

The frozen hypotheses are defined on the raw gaps, so the H2 outcome stands as reported. The two analyses answer different questions: per edit as applied, CLIP loses most when colour is removed; at equal perceptual edit size, cited content and faces matter more than colour in every encoder.

## 4.4 Sensitivity analyses

H1 held in every sensitivity analysis: all content and face gaps stayed above zero in all three encoders, though the content gap shrank to about {{lit:0.01|results/stats/sensitivity.csv|S4_strict_region_controls content mean_gap (0.0079-0.0115)|S4_strict_region_controls,clip_l14,content,blur,gap,,2207,1299,0\.0105}} with position-matched controls only (Table 8, Figure 3).

Table: Table 8. Sensitivity analyses: mean gap [95% CI].

| Analysis | Cue / variant | n | CLIP ViT-B/32 | CLIP ViT-L/14 | SigLIP 2 |
|---|---|---|---|---|---|
| Primary | Content / blur | {{pg.clip_b32.content.n_annotations|i}} | {{pg.clip_b32.content.mean_gap|f3}} [{{pg.clip_b32.content.ci_low|f3}}, {{pg.clip_b32.content.ci_high|f3}}] | {{pg.clip_l14.content.mean_gap|f3}} [{{pg.clip_l14.content.ci_low|f3}}, {{pg.clip_l14.content.ci_high|f3}}] | {{pg.siglip2.content.mean_gap|f3}} [{{pg.siglip2.content.ci_low|f3}}, {{pg.siglip2.content.ci_high|f3}}] |
| S1 second variant | Colour / hue rotation | {{sens.S1_second_variants.clip_b32.colour.n_annotations|i}} | {{sens.S1_second_variants.clip_b32.colour.mean_gap|f3}} [{{sens.S1_second_variants.clip_b32.colour.ci_low|f3}}, {{sens.S1_second_variants.clip_b32.colour.ci_high|f3}}] | {{sens.S1_second_variants.clip_l14.colour.mean_gap|f3}} [{{sens.S1_second_variants.clip_l14.colour.ci_low|f3}}, {{sens.S1_second_variants.clip_l14.colour.ci_high|f3}}] | {{sens.S1_second_variants.siglip2.colour.mean_gap|f3}} [{{sens.S1_second_variants.siglip2.colour.ci_low|f3}}, {{sens.S1_second_variants.siglip2.colour.ci_high|f3}}] |
| S1 second variant | Content / mean fill | {{sens.S1_second_variants.clip_b32.content.n_annotations|i}} | {{sens.S1_second_variants.clip_b32.content.mean_gap|f3}} [{{sens.S1_second_variants.clip_b32.content.ci_low|f3}}, {{sens.S1_second_variants.clip_b32.content.ci_high|f3}}] | {{sens.S1_second_variants.clip_l14.content.mean_gap|f3}} [{{sens.S1_second_variants.clip_l14.content.ci_low|f3}}, {{sens.S1_second_variants.clip_l14.content.ci_high|f3}}] | {{sens.S1_second_variants.siglip2.content.mean_gap|f3}} [{{sens.S1_second_variants.siglip2.content.ci_low|f3}}, {{sens.S1_second_variants.siglip2.content.ci_high|f3}}] |
| S1 second variant | Face / mean fill | {{sens.S1_second_variants.clip_b32.face.n_annotations|i}} | {{sens.S1_second_variants.clip_b32.face.mean_gap|f3}} [{{sens.S1_second_variants.clip_b32.face.ci_low|f3}}, {{sens.S1_second_variants.clip_b32.face.ci_high|f3}}] | {{sens.S1_second_variants.clip_l14.face.mean_gap|f3}} [{{sens.S1_second_variants.clip_l14.face.ci_low|f3}}, {{sens.S1_second_variants.clip_l14.face.ci_high|f3}}] | {{sens.S1_second_variants.siglip2.face.mean_gap|f3}} [{{sens.S1_second_variants.siglip2.face.ci_low|f3}}, {{sens.S1_second_variants.siglip2.face.ci_high|f3}}] |
| S2 face-word subset (post hoc) | Face / blur | {{sens.S2_face_word_posthoc.clip_b32.face.n_annotations|i}} | {{sens.S2_face_word_posthoc.clip_b32.face.mean_gap|f3}} [{{sens.S2_face_word_posthoc.clip_b32.face.ci_low|f3}}, {{sens.S2_face_word_posthoc.clip_b32.face.ci_high|f3}}] | {{sens.S2_face_word_posthoc.clip_l14.face.mean_gap|f3}} [{{sens.S2_face_word_posthoc.clip_l14.face.ci_low|f3}}, {{sens.S2_face_word_posthoc.clip_l14.face.ci_high|f3}}] | {{sens.S2_face_word_posthoc.siglip2.face.mean_gap|f3}} [{{sens.S2_face_word_posthoc.siglip2.face.ci_low|f3}}, {{sens.S2_face_word_posthoc.siglip2.face.ci_high|f3}}] |
| S3 faces in cited figure | Face / blur | {{sens.S3_faces_in_cited_figure.clip_b32.face.n_annotations|i}} | {{sens.S3_faces_in_cited_figure.clip_b32.face.mean_gap|f3}} [{{sens.S3_faces_in_cited_figure.clip_b32.face.ci_low|f3}}, {{sens.S3_faces_in_cited_figure.clip_b32.face.ci_high|f3}}] | {{sens.S3_faces_in_cited_figure.clip_l14.face.mean_gap|f3}} [{{sens.S3_faces_in_cited_figure.clip_l14.face.ci_low|f3}}, {{sens.S3_faces_in_cited_figure.clip_l14.face.ci_high|f3}}] | {{sens.S3_faces_in_cited_figure.siglip2.face.mean_gap|f3}} [{{sens.S3_faces_in_cited_figure.siglip2.face.ci_low|f3}}, {{sens.S3_faces_in_cited_figure.siglip2.face.ci_high|f3}}] |
| S4 position-matched controls | Content / blur | {{sens.S4_strict_region_controls.clip_b32.content.n_annotations|i}} | {{sens.S4_strict_region_controls.clip_b32.content.mean_gap|f3}} [{{sens.S4_strict_region_controls.clip_b32.content.ci_low|f3}}, {{sens.S4_strict_region_controls.clip_b32.content.ci_high|f3}}] | {{sens.S4_strict_region_controls.clip_l14.content.mean_gap|f3}} [{{sens.S4_strict_region_controls.clip_l14.content.ci_low|f3}}, {{sens.S4_strict_region_controls.clip_l14.content.ci_high|f3}}] | {{sens.S4_strict_region_controls.siglip2.content.mean_gap|f3}} [{{sens.S4_strict_region_controls.siglip2.content.ci_low|f3}}, {{sens.S4_strict_region_controls.siglip2.content.ci_high|f3}}] |
| S4 position-matched controls | Face / blur | {{sens.S4_strict_region_controls.clip_b32.face.n_annotations|i}} | {{sens.S4_strict_region_controls.clip_b32.face.mean_gap|f3}} [{{sens.S4_strict_region_controls.clip_b32.face.ci_low|f3}}, {{sens.S4_strict_region_controls.clip_b32.face.ci_high|f3}}] | {{sens.S4_strict_region_controls.clip_l14.face.mean_gap|f3}} [{{sens.S4_strict_region_controls.clip_l14.face.ci_low|f3}}, {{sens.S4_strict_region_controls.clip_l14.face.ci_high|f3}}] | {{sens.S4_strict_region_controls.siglip2.face.mean_gap|f3}} [{{sens.S4_strict_region_controls.siglip2.face.ci_low|f3}}, {{sens.S4_strict_region_controls.siglip2.face.ci_high|f3}}] |
| S5 blur control only | Colour / desaturation | {{sens.S5a_colour_blur_control_only.clip_b32.colour.n_annotations|i}} | {{sens.S5a_colour_blur_control_only.clip_b32.colour.mean_gap|f3}} [{{sens.S5a_colour_blur_control_only.clip_b32.colour.ci_low|f3}}, {{sens.S5a_colour_blur_control_only.clip_b32.colour.ci_high|f3}}] | {{sens.S5a_colour_blur_control_only.clip_l14.colour.mean_gap|f3}} [{{sens.S5a_colour_blur_control_only.clip_l14.colour.ci_low|f3}}, {{sens.S5a_colour_blur_control_only.clip_l14.colour.ci_high|f3}}] | {{sens.S5a_colour_blur_control_only.siglip2.colour.mean_gap|f3}} [{{sens.S5a_colour_blur_control_only.siglip2.colour.ci_low|f3}}, {{sens.S5a_colour_blur_control_only.siglip2.colour.ci_high|f3}}] |
| S5 noise control only | Colour / desaturation | {{sens.S5b_colour_noise_control_only.clip_b32.colour.n_annotations|i}} | {{sens.S5b_colour_noise_control_only.clip_b32.colour.mean_gap|f3}} [{{sens.S5b_colour_noise_control_only.clip_b32.colour.ci_low|f3}}, {{sens.S5b_colour_noise_control_only.clip_b32.colour.ci_high|f3}}] | {{sens.S5b_colour_noise_control_only.clip_l14.colour.mean_gap|f3}} [{{sens.S5b_colour_noise_control_only.clip_l14.colour.ci_low|f3}}, {{sens.S5b_colour_noise_control_only.clip_l14.colour.ci_high|f3}}] | {{sens.S5b_colour_noise_control_only.siglip2.colour.mean_gap|f3}} [{{sens.S5b_colour_noise_control_only.siglip2.colour.ci_low|f3}}, {{sens.S5b_colour_noise_control_only.siglip2.colour.ci_high|f3}}] |
| S5 incl. flagged controls | Colour / desaturation | {{sens.S5c_colour_incl_unmatched.clip_b32.colour.n_annotations|i}} | {{sens.S5c_colour_incl_unmatched.clip_b32.colour.mean_gap|f3}} [{{sens.S5c_colour_incl_unmatched.clip_b32.colour.ci_low|f3}}, {{sens.S5c_colour_incl_unmatched.clip_b32.colour.ci_high|f3}}] | {{sens.S5c_colour_incl_unmatched.clip_l14.colour.mean_gap|f3}} [{{sens.S5c_colour_incl_unmatched.clip_l14.colour.ci_low|f3}}, {{sens.S5c_colour_incl_unmatched.clip_l14.colour.ci_high|f3}}] | {{sens.S5c_colour_incl_unmatched.siglip2.colour.mean_gap|f3}} [{{sens.S5c_colour_incl_unmatched.siglip2.colour.ci_low|f3}}, {{sens.S5c_colour_incl_unmatched.siglip2.colour.ci_high|f3}}] |
| S6 content-only annotations | Content / blur | {{sens.S6_content_or_face_only.clip_b32.content.n_annotations|i}} | {{sens.S6_content_or_face_only.clip_b32.content.mean_gap|f3}} [{{sens.S6_content_or_face_only.clip_b32.content.ci_low|f3}}, {{sens.S6_content_or_face_only.clip_b32.content.ci_high|f3}}] | {{sens.S6_content_or_face_only.clip_l14.content.mean_gap|f3}} [{{sens.S6_content_or_face_only.clip_l14.content.ci_low|f3}}, {{sens.S6_content_or_face_only.clip_l14.content.ci_high|f3}}] | {{sens.S6_content_or_face_only.siglip2.content.mean_gap|f3}} [{{sens.S6_content_or_face_only.siglip2.content.ci_low|f3}}, {{sens.S6_content_or_face_only.siglip2.content.ci_high|f3}}] |
| S6 face-only annotations | Face / blur | {{sens.S6_content_or_face_only.clip_b32.face.n_annotations|i}} | {{sens.S6_content_or_face_only.clip_b32.face.mean_gap|f3}} [{{sens.S6_content_or_face_only.clip_b32.face.ci_low|f3}}, {{sens.S6_content_or_face_only.clip_b32.face.ci_high|f3}}] | {{sens.S6_content_or_face_only.clip_l14.face.mean_gap|f3}} [{{sens.S6_content_or_face_only.clip_l14.face.ci_low|f3}}, {{sens.S6_content_or_face_only.clip_l14.face.ci_high|f3}}] | {{sens.S6_content_or_face_only.siglip2.face.mean_gap|f3}} [{{sens.S6_content_or_face_only.siglip2.face.ci_low|f3}}, {{sens.S6_content_or_face_only.siglip2.face.ci_high|f3}}] |

![Figure 3. Mean gap [95% CI] in the primary and sensitivity analyses, per encoder.](figures/fig3_sensitivity.png){#fig:sens}

Face results are stable. Restricting to explanations with an explicit face word (S2), which raises the tagger's face precision from {{llm.FACE_BODY.precision|f3}} to {{d.fw_prec|f3}}, or to faces inside the cited figure (S3), leaves the face gap essentially unchanged. Colour results do not depend on the control type (S5) and persist under hue rotation (S1), though hue rotation gives smaller gaps for the CLIP encoders.

The content gap is smaller with position-matched controls (S4: {{min.sens.S4_strict_region_controls.content.mean_gap|f3}}–{{max.sens.S4_strict_region_controls.content.mean_gap|f3}} versus {{min.pg.content.mean_gap|f3}}–{{max.pg.content.mean_gap|f3}}). S4 covers a different subset, objects compact enough for a shifted copy to fit, while blob controls were used for larger or more scattered objects, so S4 does not separate the effect of control type from that of object type. For SigLIP 2, the colour gap ({{pg.siglip2.colour.mean_gap|f3}}) exceeds the S4 content gap, so its H2 ordering does not hold under strict controls.

## 4.5 Exploratory: is colour reliance specific to viewers who cite colour?

On the same paintings, the emotions of viewers who cited colour lost more probability under desaturation than those of other viewers, mostly because of which emotions colour-citing viewers report. This analysis was defined after the frozen results and is exploratory.

A colour edit is identical for all viewers of a painting, so on a given painting the gap differs between viewers only through the emotion they reported. The analysis therefore asks whether colour-citing viewers report the emotions that the model ties most to colour. It covers {{d.cs_artworks_both|i}} artworks that have both colour-citing and other annotations ({{cs0.n_artworks|i}} after excluding artworks with unmatched controls; {{cs0.n_ann_citing|i}} colour-citing and {{cs0.n_ann_noncolour|i}} other annotations). Table 9 gives the raw difference (mean gap of colour-citing minus other annotations, artwork-cluster bootstrap) and the difference adjusted in a mixed model with emotion as a fixed effect and a random intercept per artwork (desaturation p = {{cs.clip_b32.desat.all_noncolour.mm_p|pv}}, {{cs.clip_l14.desat.all_noncolour.mm_p|pv}} and {{cs.siglip2.desat.all_noncolour.mm_p|pv}} for the three encoders). Restricting the comparison group to viewers who cited content or a face gave the same results (Figure 4).

Table: Table 9. Exploratory, post hoc: colour-citing minus other annotations on the same artworks.

| Encoder | Raw difference, desaturation [95% CI] | Adjusted for emotion [95% CI] | Adjusted, hue rotation [95% CI] |
|---|---|---|---|
| CLIP ViT-B/32 | {{cs.clip_b32.desat.all_noncolour.diff|s3}} [{{cs.clip_b32.desat.all_noncolour.ci_low|f3}}, {{cs.clip_b32.desat.all_noncolour.ci_high|f3}}] | {{cs.clip_b32.desat.all_noncolour.mm_coef_cites|s3}} [{{cs.clip_b32.desat.all_noncolour.mm_ci_low|f3}}, {{cs.clip_b32.desat.all_noncolour.mm_ci_high|f3}}] | {{cs.clip_b32.huerot.all_noncolour.mm_coef_cites|s3}} [{{cs.clip_b32.huerot.all_noncolour.mm_ci_low|f3}}, {{cs.clip_b32.huerot.all_noncolour.mm_ci_high|f3}}] |
| CLIP ViT-L/14 | {{cs.clip_l14.desat.all_noncolour.diff|s3}} [{{cs.clip_l14.desat.all_noncolour.ci_low|f3}}, {{cs.clip_l14.desat.all_noncolour.ci_high|f3}}] | {{cs.clip_l14.desat.all_noncolour.mm_coef_cites|s3}} [{{cs.clip_l14.desat.all_noncolour.mm_ci_low|f3}}, {{cs.clip_l14.desat.all_noncolour.mm_ci_high|f3}}] | {{cs.clip_l14.huerot.all_noncolour.mm_coef_cites|s3}} [{{cs.clip_l14.huerot.all_noncolour.mm_ci_low|f3}}, {{cs.clip_l14.huerot.all_noncolour.mm_ci_high|f3}}] |
| SigLIP 2 | {{cs.siglip2.desat.all_noncolour.diff|s3}} [{{cs.siglip2.desat.all_noncolour.ci_low|f3}}, {{cs.siglip2.desat.all_noncolour.ci_high|f3}}] | {{cs.siglip2.desat.all_noncolour.mm_coef_cites|s3}} [{{cs.siglip2.desat.all_noncolour.mm_ci_low|f3}}, {{cs.siglip2.desat.all_noncolour.mm_ci_high|f3}}] | {{cs.siglip2.huerot.all_noncolour.mm_coef_cites|s3}} [{{cs.siglip2.huerot.all_noncolour.mm_ci_low|f3}}, {{cs.siglip2.huerot.all_noncolour.mm_ci_high|f3}}] |

![Figure 4. Exploratory, post hoc: mean colour gap of colour-citing minus non-colour annotations on the same artworks (95% artwork-cluster bootstrap CIs).](figures/colour_specificity_forest.png){#fig:spec}

Most of the raw difference reflects which emotions colour-citing viewers report. A small residual remains for desaturation in all three encoders, but none for hue rotation: the models' colour reliance follows viewers' stated reasons mainly through how much colour a painting has, not through specific hues. About half of the colour-citing annotations ({{cs0.n_citing_with_same_emotion_noncolour_partner|i}} of {{cs0.n_ann_citing|i}}) share their emotion with another viewer of the same painting and so contribute no contrast, and probabilities vary by up to {{lit:10^−3^|docs/ArtCue paper Method sections (draft).pdf|4.5 (fp16 batch-composition noise)|up to 10⁻³ with the composition}} with the composition of the half-precision encoding batch, so the adjusted effects should be read as small.

# 5 Discussion

**What H1 means.** Across three encoders and two edit variants, removing the object or face a viewer cited lowers the model's probability for that viewer's emotion more than removing an equally large uncited region. The effect is small per annotation but consistent, and it survives restriction to explicit face words, to faces inside the cited figure, and to strictly position-matched controls. Linear probes on frozen encoders therefore inherit a sensitivity to the parts of a painting that viewers name as reasons. This is alignment with stated reasons, not evidence that the model reasons as viewers do: a model could rely on a cited boat because boats co-occur with an emotion in the training data, without anything resembling the viewer's appraisal.

**Why CLIP may rely on colour.** The H2 prediction, that colour matters least, failed for both CLIP models. We offer two hypotheses, neither tested here. First, CLIP's image features may encode global colour statistics strongly enough that a whole-image desaturation moves the representation further, in directions the emotion probe uses, than a local blur does. Second, colour–emotion associations present in web image–text data [CITATION NEEDED: colour–emotion associations in image–text training data] may be learned by contrastive pre-training and carried into the probe. SigLIP 2, whose training data and objective differ [@tschannen2025siglip2], showed the predicted ordering on raw gaps. Which property of the encoder is responsible cannot be determined from three encoders.

**Raw versus adjusted comparison.** The ordering of cues depends on the question. Per edit as applied, CLIP loses most when colour is removed, which is what matters to a user who desaturates an image. At equal perceptual edit size, content and faces matter more than colour in every encoder, which is closer to asking which cue carries more emotion information per unit of change. The hypotheses were frozen on raw gaps, and we report H2 as refuted for CLIP; the adjusted model is a pre-specified secondary analysis that qualifies, rather than reverses, that result. Edit size is not a nuisance variable that can be removed without cost: a global colour edit and a local blur cannot be made identical, and LPIPS is one of several possible measures of their size.

**Colour specificity is mostly emotion-driven.** The exploratory analysis shows that colour reliance is larger for viewers who cite colour, but most of that difference is explained by the emotions those viewers choose. Because the edited image is the same for every viewer of a painting, the contrast cannot isolate the act of citing colour; it shows that viewers who name colour tend to report emotions that the model ties to colour, mainly through how much colour a painting has rather than through specific hues. This analysis was defined after the frozen results and should be read as a description that generates hypotheses.

**Implications for emotion classifiers as judges.** Affective image editing methods are often evaluated by asking an emotion classifier whether the edited image now evokes the target emotion [@guo2026iecla]. Our results suggest that such judges respond to the cues viewers name, but with encoder-specific weights: a CLIP-based judge will reward colour changes strongly, a SigLIP 2-based judge will weight depicted content more. Reporting the encoder behind a judge, and testing its cue reliance with matched controls as done here, would make such evaluations easier to interpret.

# 6 Limitations

- **One dataset.** All results come from one {{clean.artworks|i}}-artwork subset of ArtEmis [CONFIRM VERSION: v1.0 assumed], with WikiArt paintings and English explanations.
- **Linear probes on frozen encoders.** The models tested are linear probes; fine-tuned or generative models may rely on cues differently.
- **Three cue types.** Only colour/light, content and face/body are tested. Style and form, and references beyond the image, were tagged but not edited.
- **LLM tags.** Group membership comes from LLM tags. FACE_BODY is over-predicted (precision {{llm.FACE_BODY.precision|f3}}); the face-word subset (S2) and faces inside the cited figure (S3) address this and leave the face gap essentially unchanged.
- **Localisable content only.** The content group is limited to cues SAM 3 can localise; abstract or scene-level content ("scene", "life") drops out.
- **Blob controls.** {{d.content_area_matched_blobs|i}} of {{pg.clip_b32.content.n_annotations|i}} content annotations use area-matched blob controls. In the mask check, the first control lay on the same kind of object as the cited one in {{d.qa_blue_yes|i}} of {{d.qa_n|i}} rows (all blob controls), which may bias those gaps towards zero; only the first of the controls was checked.
- **Colour controls.** Blur and noise were used as colour controls, instead of brightness, because brightness is part of the colour/light cue; other controls could give different colour gaps.
- **Numerical noise.** The encoders run in half precision, and probabilities vary by up to {{lit:10^−3^|docs/ArtCue paper Method sections (draft).pdf|4.5 (fp16 batch-composition noise)|up to 10⁻³ with the composition}} with the composition of the encoding batch; this is small relative to the primary gaps but not to the adjusted exploratory effects.
- **Stated reasons are not causes.** The gap measures alignment with what viewers say, not the psychological cause of their emotion.
- **Mask quality check after the statistics.** The manual mask check was done after the statistics were run, on {{d.qa_n|i}} content rows.
- **No human ratings of edited images.** We did not ask viewers whether the edited images still evoke the same emotion, so we cannot say whether the model's drop matches a human one.

# 7 Conclusion

We asked whether artwork emotion models rely on the cues viewers cite. Removing the object or face a viewer named lowered three encoders' probability for that viewer's emotion more than removing a matched uncited region, so H1 is supported. The predicted weakness on colour did not hold for CLIP, which relied most on cited colour per edit as applied, while SigLIP 2 showed the predicted ordering; at equal edit size, colour fell below content in all three encoders. The test, the validated tagging pipeline and the matched-control design can be applied to other models and datasets, and to emotion classifiers used as judges of affective image edits.

# Statements and declarations

**Data availability.** ArtEmis is available from its authors under a licence for non-commercial research use; the images and annotations used here cannot be redistributed by us. The cue tags, gold labels, analysis code and aggregated results are available for research use [AUTHORS DECIDE: repository, access conditions and licence].

**Use of AI tools.** The study's cue tagging was done by a large language model, Qwen3-8B, as described in Section 3.3. A general-purpose AI assistant was used to suggest labels during adjudication (final labels are the annotators' decisions; Section 3.2), for coding assistance, and for drafting and editing the manuscript. The authors reviewed all outputs and take full responsibility for the content. [CONFIRM: TIIS policy wording on AI tools; add an acknowledgement line if required.]

**Ethics.** The study analyses existing public data (ArtEmis). The human annotation consisted of the authors tagging existing explanations; no new data were collected from participants. [CONFIRM: whether the authors' institution requires an ethics statement or exemption for this design.]

**Conflict of interest.** [AUTHORS DECIDE: conflict-of-interest statement.]

**Funding.** [AUTHORS DECIDE: funding statement.]

**Acknowledgements.** [AUTHORS DECIDE: acknowledgements.]

# References
