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

Emotion models for visual art are evaluated on whether they predict the emotion a viewer reports, not on whether they respond to the reasons the viewer gives. We test whether they do. Using a subset of ArtEmis in which each viewer chose an emotion and explained it, we tagged the cue each explanation cites (colour or light, depicted content, or a face or figure) with a local large language model validated against two human annotators (macro F1 0.794 on held-out items). For each test annotation we removed the cited cue from the image, by desaturation or by blurring a segmentation mask of the cited object or face, and compared the drop in a linear emotion probe's probability for the viewer's emotion with the drop after an equally large edit of an uncited cue. Across 4,471 colour, 5,702 content and 4,582 face annotations and three frozen encoders (CLIP ViT-B/32, CLIP ViT-L/14, SigLIP 2), removing the cited object or face lowered the probability more than removing a matched uncited region in all three encoders, so models rely on the cues viewers cite. Contrary to our hypothesis that colour matters least, both CLIP models relied most on cited colour; the predicted ordering held only for SigLIP 2. Adjusted for edit size, colour fell below content in all three encoders. An exploratory analysis shows that colour reliance is larger for viewers who cite colour, mostly because of the emotions they report. The study provides a reusable test of whether emotion models align with viewers' stated reasons.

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

We use a 20,000-artwork subset of ArtEmis [@achlioptas2021artemis] [CONFIRM VERSION: ArtEmis v1.0 is assumed for this subset], in which each viewer chose one of nine emotions for a WikiArt painting and wrote an explanation of why. The subset holds 111,713 annotations (median 5 per artwork) and is split by artwork into 14,000 training, 3,000 validation and 3,000 test artworks, so no painting appears in two splits.

Cleaning was applied before any modelling. Every image was checked to open, and none was dropped. Near-duplicate paintings were found with a difference hash [CITATION NEEDED: difference hash (dHash) method] (Hamming distance ≤ 2) and kept within one split. Near black-and-white artworks were flagged with the Hasler–Süsstrunk colourfulness score [@hasler2003colorfulness] (< 15; sensitivity thresholds 10 and 20); this flags 2,132 artworks, which are excluded from the colour analysis only. Explanations that were empty, shorter than three words or not in English were removed. Annotations labelled "something else" are kept for training but excluded from the cue analysis, because they name no emotion to test. The entropy of each artwork's emotion distribution was computed as a control variable.

After cleaning, 111,616 annotations remain. The test split holds 16,613 annotations, of which 14,878 enter the cue analysis. ArtEmis is licensed for non-commercial research; all data and images stayed on a local machine.

## 3.2 Human cue annotation

Two annotators independently tagged the same 300 test explanations with the cue each viewer named as the reason for their emotion. Agreement was high for colour/light (κ = 0.94) and substantial for content (0.66) and face/body (0.69).

**Codebook.** The codebook has five cue labels plus UNCLEAR and is multi-label: COLOUR_LIGHT (hue, brightness, contrast, light, shadow), CONTENT (a depicted object, place, animal, action or event), FACE_BODY (a figure's expression, gaze, posture or gesture), STYLE_FORM (brushwork, texture, composition, technique), BEYOND (something outside the image: a memory, another work, knowledge, the title or artist, personal taste, a simile about the whole painting) and UNCLEAR (no codable reason; always alone). Edge-case rules fix recurring decisions, for example that the colour of a named object counts as both COLOUR_LIGHT and CONTENT. For CONTENT and FACE_BODY the annotator also copies the cited noun phrase, which later serves as the text prompt for segmentation; a figure referred to only by a pronoun is written as a plain figure word (man, woman, people), and "empty" marks a cue with no nameable object.

**Sample and procedure.** We drew 300 test explanations stratified by emotion (at least 15 per emotion; "something else" excluded). Both annotators tagged all items in a web application that showed only the viewer's emotion and explanation, never the painting or any model output. The first 30 items were a pilot used to refine the codebook; the remaining 270 form the main pass.

**Agreement.** Table 1 gives Cohen's κ [@cohen1960kappa] per label on the main pass (n = 270), computed on the annotators' original, independent labels. Agreement on BEYOND was moderate: the annotators differed mainly on whether interpretations of depicted content count as references outside the image. This rule was clarified and the cases resolved during adjudication. BEYOND items receive no image edit, so the label mainly affects which annotations enter the content group, which the LLM evaluation below accounts for. UNCLEAR was too rare for a stable κ (about 2 items per annotator), so we report counts only.

Table: Table 1. Inter-annotator agreement on the main pass (n = 270).

| Label | Agreement (%) | Cohen's κ |
|---|---|---|
| COLOUR_LIGHT | 97.4 | 0.944 |
| CONTENT | 86.3 | 0.658 |
| FACE_BODY | 91.5 | 0.692 |
| STYLE_FORM | 91.5 | 0.771 |
| BEYOND | 77.8 | 0.449 |
| UNCLEAR | 99.3 | 0.496 |

**Adjudication.** Disagreements were resolved by the two annotators in an adjudication tool that could optionally display label suggestions from a general-purpose AI assistant (not the tagging model); final labels are the annotators' decisions. Before adjudication, the BEYOND and UNCLEAR rules were clarified and both annotators revised their sheets without blinding; these revisions count as adjudication, not reliability. The result is one gold label set for all items. Section 3.3 shows that this assistance did not inflate the LLM evaluation.

## 3.3 LLM cue tagging and validation

A local large language model (LLM) tagged the cues in all 14,878 test explanations, and on 250 held-out items it matched the human gold labels with macro F1 = 0.794 over the three analysed cues.

**Tagging.** Qwen3-8B [@yang2025qwen3] (Hugging Face transformers, thinking mode off, batch size 16) received the codebook and 11 worked examples as its instructions and returned the six labels plus the cited noun phrase as JSON. The prompt was developed on 50 of the 300 human-tagged items and frozen before any human labels were seen; the remaining 250 items serve as a held-out test. Outputs varied slightly with batch size (4 of 300 items differed between batch sizes 16 and 32), so the batch size is part of the frozen setting. All outputs parsed. On the test split the LLM tagged 4,787 annotations COLOUR_LIGHT, 10,235 CONTENT and 5,364 FACE_BODY.

**Held-out accuracy.** Table 2 reports agreement with gold on the 250 held-out items. For colour/light the LLM agrees with gold almost as closely as the two annotators agreed with each other (κ 0.920 vs 0.944). CONTENT κ is lower than its F1 because CONTENT is present on most items. BEYOND agreement depends on the reference: F1 is 0.698 against the gold labels on all 250 held-out items and 0.809 on the 195 items on which the annotators had agreed independently; BEYOND is not used in the analysis.

Table: Table 2. LLM tags against human gold on held-out items (n = 250).

| Label | Precision | Recall | F1 | Cohen's κ |
|---|---|---|---|---|
| COLOUR_LIGHT | 0.976 | 0.920 | 0.947 | 0.920 |
| CONTENT | 0.925 | 0.814 | 0.866 | 0.575 |
| FACE_BODY | 0.415 | 0.907 | 0.569 | 0.436 |
| STYLE_FORM | 0.943 | 0.516 | 0.667 | 0.593 |
| BEYOND | 0.815 | 0.611 | 0.698 | 0.656 |
| UNCLEAR | 0.400 | 0.667 | 0.500 | 0.492 |

**Noun phrases.** On the 203 held-out items whose gold has CONTENT or FACE_BODY, the LLM's noun phrase shared at least one object with an annotator's phrase in 82.8% of cases (exact set match 59.1%). Phrases were compared after normalising case, separators, order, leading articles and pronouns, and counted as matching if they matched either annotator.

**Face/body over-prediction.** The LLM tagged FACE_BODY on 37.6% of held-out items against 17.2% in gold (precision 0.415). The face group therefore includes annotations that cite no face. As a post-hoc sensitivity check, defined before any gap was computed, we also analyse the subset whose explanation contains an explicit face word (25 words such as face, eyes, smile, frown, gaze, mouth). On the held-out items this subset has FACE_BODY precision 0.840 and recall 0.488; it covers 1,760 of the 5,364 face-tagged test annotations.

**Robustness to AI-assisted adjudication.** Rescoring the LLM only on items where the two annotators had agreed independently before adjudication gives macro F1 = 0.797 for colour, content and face (0.794 on all 250), so the assisted adjudication did not inflate the result.

## 3.4 Emotion probes

Linear probes on three frozen image encoders predict the dominant emotion of a test artwork with tie-aware accuracy 0.55–0.59, against 0.45 for a prior baseline; they are diagnostic instruments for measuring cue reliance, not competitive emotion classifiers.

**Encoders.** We use CLIP ViT-B/32 and CLIP ViT-L/14 (224 px) [@radford2021clip] and SigLIP 2 so400m/14 at 384 px [@tschannen2025siglip2], all frozen and run in half precision. Each image is resized so its longest side is 512 px and padded to a square with a neutral colour before the encoder's own preprocessing, so that no part of the painting is cropped. The same preparation is used for every edited image in Section 3.5. Image features are L2-normalised.

**Training.** For each artwork, the target is the distribution of its viewers' nine emotion choices. One linear layer per encoder is trained on the 14,000 training artworks with soft cross-entropy (AdamW, learning rate 10^−3^, batch 512, early stopping on validation loss with patience 15). Weight decay was selected on the validation split; validation loss was insensitive to it (differences < 10^−3^). The probes did not overfit: training accuracy was 1–3 points above validation accuracy.

**Test results.** A quarter of test artworks (752 of 3,000) have a tie for the most frequent emotion, so we count a prediction as correct if it matches any emotion tied for first (Table 3).

Table: Table 3. Probe results on the 3,000 test artworks.

| Model | Tie-aware accuracy | Accuracy, untied artworks (n = 2,248) | Macro F1 | Soft cross-entropy |
|---|---|---|---|---|
| Prior baseline | 0.448 | 0.405 | 0.059 | 2.003 |
| CLIP ViT-B/32 | 0.547 | 0.513 | 0.273 | 1.822 |
| CLIP ViT-L/14 | 0.587 | 0.556 | 0.323 | 1.787 |
| SigLIP 2 | 0.586 | 0.553 | 0.325 | 1.776 |

Strict accuracy, breaking ties by the canonical emotion order, is 0.453, 0.490 and 0.487 for the three encoders (prior 0.358). Macro F1 is low because rare emotions such as anger and disgust are seldom predicted.

**Context.** Viewer responses are highly subjective: a single viewer's emotion matched the plurality of the other viewers of the same artwork only 41.6% of the time (tie-aware, 16,610 test annotations). This figure is not a ceiling for the probes, which are scored against the plurality of all viewers, but it shows how much of the target is disagreement rather than signal. The tie-aware and human reference figures were computed after the analysis plan was frozen and are reported for context only.

## 3.5 Cue-targeted edits and matched controls

For each test annotation we remove the cue the viewer cited and, as a control, a comparable cue they did not cite, following the reference-intervention design of IECLA [@guo2026iecla]. All edits are applied to the 512-px working image before padding.

**Cue groups.** Group membership comes from the frozen LLM tags (Section 3.3); an annotation citing several cues enters several groups. *Colour*: tagged COLOUR_LIGHT, artwork not near black-and-white. *Content*: tagged CONTENT, with a usable mask of the cited noun phrase. *Face*: tagged FACE_BODY, with a usable face mask.

**Colour edits.** The main edit is luminance-preserving desaturation: the CIELAB chroma channels (a\*, b\*) are set to zero, which keeps lightness L\* (maximum change 0.24 in a test image [CONFIRM: no results file records the maximum L\* change; source is the draft only]). A second variant rotates hue by 180° in the a\*–b\* plane, keeping lightness and chroma. Controls change properties the colour/light label does not cover: a global Gaussian blur and additive Gaussian noise, each tuned by binary search to the same perceptual distance from the original as the cited edit (LPIPS, AlexNet) [@zhang2018lpips]. A control more than 20% off that distance is flagged and excluded from the primary analysis. Brightness was not used as a control, because brightness is itself part of the colour/light cue.

**Masks.** SAM 3 [@carion2025sam3] segments each item of the cited noun phrase by text prompt (instances with score ≥ 0.5, union over items); faces are segmented with the prompt "face". If the noun phrase names something SAM 3 finds, only faces lying at least half inside it are used; otherwise all faces in the painting are used, and the mode is recorded. A mask is usable if it covers 0.2–50% of the image; larger masks leave no room for an area-matched control.

**Content and face edits.** The main edit is a strong Gaussian blur (σ = 4% of the longest side) inside the feathered mask; the second variant fills the mask with the image's mean colour.

**Region controls.** Each cited mask is paired with up to five controls: the same mask shape moved to other positions, so area is matched exactly. A control may overlap the cited region by at most 10% of its area and must lie at a similar distance from the image centre (within 0.20 of the normalised distance). For face cues, controls also avoid every other face in the painting. If fewer than two such positions exist, the position rule is relaxed; if no shifted copy fits, the controls are area-matched blob regions in the uncited part of the image (a feasibility change made before the full run). Each row records which rule applied. The control receives the same edit as the cited region.

**Visual checks.** Random edits were inspected on contact sheets showing the original, the cited edit and one control (20 random sheets per cue) [CONFIRM: the draft says "about 100 randomly chosen edits per type"; the provenance record shows 20 per cue]; see Section 4.1.

## 3.6 Cue-reliance gap and statistical analysis

The cue-reliance gap measures how much more a probe's probability for the viewer's emotion falls when the cited cue is removed than when a matched uncited cue is removed; a positive gap means the model relies on the cue the viewer named. The analysis plan was fixed in code and logged before any gap was computed.

For annotation *i* with emotion *e*, original image *x*, cited edit $x_c$ and controls $x_k$ ($k = 1, \dots, K$), the gap $G_i$ is

$$G_i = \left[p(e \mid x) - p(e \mid x_c)\right] - \frac{1}{K}\sum_{k=1}^{K}\left[p(e \mid x) - p(e \mid x_k)\right] = \frac{1}{K}\sum_{k=1}^{K} p(e \mid x_k) - p(e \mid x_c)$$

The gap tests alignment with each viewer's stated reason, not the psychological cause of their emotion. The hypotheses H1–H3 are stated in Section 1. The main claim is refuted if the colour gap is at least as large as the content gap with a confidence interval excluding zero, or if no cue type shows a gap above zero. Either outcome is reported.

**Primary analysis.** The main variants are desaturation for colour and blur for content and face; colour annotations with a flagged control are excluded. For each encoder and cue we report the mean gap with a 95% percentile confidence interval from a cluster bootstrap over artworks (10,000 resamples), the median, and the share of positive gaps. H2 is tested on the differences colour − content and colour − face, resampling artworks jointly so that all cues come from the same resampled set. A linear mixed-effects model per encoder [@seabold2010statsmodels],

gap ~ cue + emotion entropy + standardised LPIPS of the cited edit + emotion + (1 | artwork),

tests the cue differences while controlling for viewer disagreement and edit size.

**Sensitivity analyses.** S1: second edit variants (hue rotation for colour, mean fill for content and face). S2: face cue restricted to explanations with an explicit face word (post hoc; Section 3.3). S3: face masks restricted to faces inside the cited figure. S4: region controls restricted to position-matched placements. S5: colour gaps per control type (blur, noise), and with flagged controls included. S6: annotations that are in only one of the content and face groups.

Analysis code is versioned with git, and all data files and analysis scripts are recorded with SHA-256 checksums in a provenance log.

# 4 Results

## 4.1 Analysed groups and edit quality

The primary analysis covers 14,755 annotations from 2,919 test artworks: 4,471 in the colour group, 5,702 in the content group and 4,582 in the face group (Table 4). The content group is restricted to cues that SAM 3 can localise; annotations whose noun phrase names no localisable object, for example "scene" or "life", drop out.

Table: Table 4. From LLM tags to analysed annotations.

| Cue | LLM-tagged | Usable mask | With controls (analysed) | Main losses |
|---|---|---|---|---|
| Colour | 4,787 | n/a | 4,471 | near black-and-white artworks (312); unmatched controls (4) |
| Content | 10,235 | 6,064 | 5,702 | object not found (2,725), mask > 50% of image (1,393), no room for a control (362) |
| Face | 5,364 | 4,618 | 4,582 | no face found (523), face too small (216), no room for a control (36) |

**Controls.** Colour controls matched the cited edit's LPIPS closely (median relative difference 0.15%); 12 of 8,950 desaturation and hue-rotation rows (4 desaturation, 8 hue rotation) exceeded the 20% limit, all because the blur could not reach the target, and are excluded. Among analysed content annotations, 2,207 used position-matched controls, 424 relaxed-position controls and 3,071 area-matched blob controls. Face controls were position-matched in 4,291 of 4,582 annotations.

**Manual mask check.** After the statistics were run, the first author checked 50 content edits (20 from qa_sheets.csv + 30 random) on images with the cited mask and the first control outlined, in a review tool that showed no gap values or model output. The cited mask covered the named object fully in 38 (76%) and at least partly in 48 (96%; 95% Wilson CI [@wilson1927probable] 87–99%). Both misses involved multi-item noun phrases. In 8 of the 50 (all blob controls), the first control lay on the same kind of object as the cited one (for example other snow, people or trees outside the mask), which may bias those gaps towards zero. A separate check of 20 face and 20 colour edits on contact sheets found no clear errors (face: 19 correct, 1 unsure; colour: 20 correct).

## 4.2 Models rely on the cues viewers cite (H1)

In all three encoders, removing the object or face a viewer cited lowered the probe's probability for that viewer's emotion more than removing a matched uncited region, so H1 is supported (Table 5, Figure 1).

Table: Table 5. Primary cue-reliance gaps. Main variants: desaturation (colour) and blur (content, face). Gap = mean probability after the matched control edits minus probability after the cited edit; 95% CIs from an artwork-cluster bootstrap (10,000 resamples).

| Encoder | Cue | n | Artworks | Mean gap [95% CI] | Median | Share > 0 |
|---|---|---|---|---|---|---|
| CLIP ViT-B/32 | Colour | 4,471 | 2,005 | 0.051 [0.047, 0.056] | 0.038 | 0.72 |
| CLIP ViT-B/32 | Content | 5,702 | 2,311 | 0.025 [0.023, 0.028] | 0.011 | 0.62 |
| CLIP ViT-B/32 | Face | 4,582 | 1,591 | 0.015 [0.012, 0.017] | 0.006 | 0.59 |
| CLIP ViT-L/14 | Colour | 4,471 | 2,005 | 0.038 [0.035, 0.042] | 0.026 | 0.70 |
| CLIP ViT-L/14 | Content | 5,702 | 2,311 | 0.023 [0.020, 0.026] | 0.010 | 0.60 |
| CLIP ViT-L/14 | Face | 4,582 | 1,591 | 0.019 [0.017, 0.022] | 0.008 | 0.60 |
| SigLIP 2 | Colour | 4,471 | 2,005 | 0.015 [0.013, 0.017] | 0.011 | 0.61 |
| SigLIP 2 | Content | 5,702 | 2,311 | 0.029 [0.026, 0.033] | 0.015 | 0.63 |
| SigLIP 2 | Face | 4,582 | 1,591 | 0.023 [0.020, 0.025] | 0.014 | 0.64 |

![Figure 1. Mean cue-reliance gap per encoder and cue with 95% artwork-cluster bootstrap CIs (main variants).](figures/fig1_gaps_forest.png){#fig:gaps}

The gaps are small in absolute terms (1.5 to 5.1 percentage points of probability) because the probes are uncertain about a subjective nine-way target, but every interval lies well above zero and the median gap is positive in all nine encoder–cue cells. Between 59% and 72% of annotations show a positive gap (Figure 2).

![Figure 2. Distribution of per-annotation gaps (main variants) per encoder and cue; diamonds mark means, bars medians.](figures/fig2_gap_distributions.png){#fig:dist}

## 4.3 Colour versus content and face (H2, H3)

Contrary to H2, both CLIP encoders relied more on cited colour than on cited content or faces, so the pre-specified refutation rule is met for CLIP ViT-B/32 and ViT-L/14; only SigLIP 2 showed the predicted ordering (H3: 1 of 3 encoders; Table 6).

Table: Table 6. H2 differences from the artwork-cluster bootstrap, with artworks resampled jointly across cues.

| Encoder | Colour − content [95% CI] | Colour − face [95% CI] | H2 | Refutation rule |
|---|---|---|---|---|
| CLIP ViT-B/32 | +0.026 [0.021, 0.031] | +0.037 [0.032, 0.042] | not supported | met |
| CLIP ViT-L/14 | +0.015 [0.011, 0.020] | +0.019 [0.014, 0.023] | not supported | met |
| SigLIP 2 | −0.014 [−0.018, −0.011] | −0.008 [−0.011, −0.005] | supported | not met |

Adjusted for edit size, the ordering changes. The colour edit alters the whole image, whereas content and face edits are local, and larger edits produce larger gaps (LPIPS coefficient +0.016 to +0.026 per standard deviation). The pre-specified mixed-effects model, which controls for edit size, viewer disagreement (emotion entropy) and emotion, places colour below content in all three encoders, and face above content (Table 7).

Table: Table 7. Mixed-effects cue coefficients (reference: content). n = 14,755 annotations from 2,919 artworks per encoder; random intercept per artwork; all models converged.

| Encoder | Colour vs content [95% CI] | Face vs content [95% CI] |
|---|---|---|
| CLIP ViT-B/32 | −0.006 [−0.009, −0.002] | +0.022 [0.019, 0.026] |
| CLIP ViT-L/14 | −0.010 [−0.013, −0.006] | +0.022 [0.019, 0.025] |
| SigLIP 2 | −0.032 [−0.036, −0.029] | +0.013 [0.010, 0.017] |

The frozen hypotheses are defined on the raw gaps, so the H2 outcome stands as reported. The two analyses answer different questions: per edit as applied, CLIP loses most when colour is removed; at equal perceptual edit size, cited content and faces matter more than colour in every encoder.

## 4.4 Sensitivity analyses

H1 held in every sensitivity analysis: all content and face gaps stayed above zero in all three encoders, though the content gap shrank to about 0.01 with position-matched controls only (Table 8, Figure 3).

Table: Table 8. Sensitivity analyses: mean gap [95% CI].

| Analysis | Cue / variant | n | CLIP ViT-B/32 | CLIP ViT-L/14 | SigLIP 2 |
|---|---|---|---|---|---|
| Primary | Content / blur | 5,702 | 0.025 [0.023, 0.028] | 0.023 [0.020, 0.026] | 0.029 [0.026, 0.033] |
| S1 second variant | Colour / hue rotation | 4,467 | 0.023 [0.020, 0.026] | 0.016 [0.013, 0.019] | 0.019 [0.016, 0.023] |
| S1 second variant | Content / mean fill | 5,702 | 0.020 [0.017, 0.023] | 0.016 [0.013, 0.019] | 0.026 [0.023, 0.030] |
| S1 second variant | Face / mean fill | 4,582 | 0.015 [0.012, 0.018] | 0.021 [0.019, 0.024] | 0.022 [0.020, 0.025] |
| S2 face-word subset (post hoc) | Face / blur | 1,562 | 0.017 [0.013, 0.020] | 0.022 [0.017, 0.026] | 0.021 [0.017, 0.025] |
| S3 faces in cited figure | Face / blur | 3,898 | 0.015 [0.012, 0.017] | 0.019 [0.016, 0.022] | 0.023 [0.020, 0.026] |
| S4 position-matched controls | Content / blur | 2,207 | 0.008 [0.005, 0.011] | 0.011 [0.008, 0.013] | 0.011 [0.008, 0.015] |
| S4 position-matched controls | Face / blur | 4,291 | 0.013 [0.011, 0.016] | 0.019 [0.016, 0.021] | 0.022 [0.019, 0.024] |
| S5 blur control only | Colour / desaturation | 4,471 | 0.049 [0.045, 0.054] | 0.036 [0.033, 0.040] | 0.015 [0.013, 0.017] |
| S5 noise control only | Colour / desaturation | 4,471 | 0.053 [0.049, 0.058] | 0.040 [0.036, 0.044] | 0.014 [0.012, 0.016] |
| S5 incl. flagged controls | Colour / desaturation | 4,475 | 0.051 [0.047, 0.056] | 0.038 [0.035, 0.042] | 0.015 [0.013, 0.017] |
| S6 content-only annotations | Content / blur | 3,786 | 0.019 [0.016, 0.022] | 0.015 [0.012, 0.018] | 0.022 [0.018, 0.025] |
| S6 face-only annotations | Face / blur | 2,666 | 0.016 [0.014, 0.019] | 0.021 [0.018, 0.024] | 0.021 [0.018, 0.024] |

![Figure 3. Mean gap [95% CI] in the primary and sensitivity analyses, per encoder.](figures/fig3_sensitivity.png){#fig:sens}

Face results are stable. Restricting to explanations with an explicit face word (S2), which raises the tagger's face precision from 0.415 to 0.840, or to faces inside the cited figure (S3), leaves the face gap essentially unchanged. Colour results do not depend on the control type (S5) and persist under hue rotation (S1), though hue rotation gives smaller gaps for the CLIP encoders.

The content gap is smaller with position-matched controls (S4: 0.008–0.011 versus 0.023–0.029). S4 covers a different subset, objects compact enough for a shifted copy to fit, while blob controls were used for larger or more scattered objects, so S4 does not separate the effect of control type from that of object type. For SigLIP 2, the colour gap (0.015) exceeds the S4 content gap, so its H2 ordering does not hold under strict controls.

## 4.5 Exploratory: is colour reliance specific to viewers who cite colour?

On the same paintings, the emotions of viewers who cited colour lost more probability under desaturation than those of other viewers, mostly because of which emotions colour-citing viewers report. This analysis was defined after the frozen results and is exploratory.

A colour edit is identical for all viewers of a painting, so on a given painting the gap differs between viewers only through the emotion they reported. The analysis therefore asks whether colour-citing viewers report the emotions that the model ties most to colour. It covers 1,919 artworks that have both colour-citing and other annotations (1,917 after excluding artworks with unmatched controls; 4,095 colour-citing and 5,780 other annotations). Table 9 gives the raw difference (mean gap of colour-citing minus other annotations, artwork-cluster bootstrap) and the difference adjusted in a mixed model with emotion as a fixed effect and a random intercept per artwork (desaturation p = 0.0033, 0.00081 and 0.0016 for the three encoders). Restricting the comparison group to viewers who cited content or a face gave the same results (Figure 4).

Table: Table 9. Exploratory, post hoc: colour-citing minus other annotations on the same artworks.

| Encoder | Raw difference, desaturation [95% CI] | Adjusted for emotion [95% CI] | Adjusted, hue rotation [95% CI] |
|---|---|---|---|
| CLIP ViT-B/32 | +0.017 [0.012, 0.021] | +0.004 [0.001, 0.006] | −0.001 [−0.003, 0.002] |
| CLIP ViT-L/14 | +0.013 [0.009, 0.017] | +0.004 [0.002, 0.006] | +0.001 [−0.001, 0.003] |
| SigLIP 2 | +0.006 [0.004, 0.008] | +0.003 [0.001, 0.005] | +0.001 [−0.001, 0.003] |

![Figure 4. Exploratory, post hoc: mean colour gap of colour-citing minus non-colour annotations on the same artworks (95% artwork-cluster bootstrap CIs).](figures/colour_specificity_forest.png){#fig:spec}

Most of the raw difference reflects which emotions colour-citing viewers report. A small residual remains for desaturation in all three encoders, but none for hue rotation: the models' colour reliance follows viewers' stated reasons mainly through how much colour a painting has, not through specific hues. About half of the colour-citing annotations (2,181 of 4,095) share their emotion with another viewer of the same painting and so contribute no contrast, and probabilities vary by up to 10^−3^ with the composition of the half-precision encoding batch, so the adjusted effects should be read as small.

# 5 Discussion

**What H1 means.** Across three encoders and two edit variants, removing the object or face a viewer cited lowers the model's probability for that viewer's emotion more than removing an equally large uncited region. The effect is small per annotation but consistent, and it survives restriction to explicit face words, to faces inside the cited figure, and to strictly position-matched controls. Linear probes on frozen encoders therefore inherit a sensitivity to the parts of a painting that viewers name as reasons. This is alignment with stated reasons, not evidence that the model reasons as viewers do: a model could rely on a cited boat because boats co-occur with an emotion in the training data, without anything resembling the viewer's appraisal.

**Why CLIP may rely on colour.** The H2 prediction, that colour matters least, failed for both CLIP models. We offer two hypotheses, neither tested here. First, CLIP's image features may encode global colour statistics strongly enough that a whole-image desaturation moves the representation further, in directions the emotion probe uses, than a local blur does. Second, colour–emotion associations present in web image–text data [CITATION NEEDED: colour–emotion associations in image–text training data] may be learned by contrastive pre-training and carried into the probe. SigLIP 2, whose training data and objective differ [@tschannen2025siglip2], showed the predicted ordering on raw gaps. Which property of the encoder is responsible cannot be determined from three encoders.

**Raw versus adjusted comparison.** The ordering of cues depends on the question. Per edit as applied, CLIP loses most when colour is removed, which is what matters to a user who desaturates an image. At equal perceptual edit size, content and faces matter more than colour in every encoder, which is closer to asking which cue carries more emotion information per unit of change. The hypotheses were frozen on raw gaps, and we report H2 as refuted for CLIP; the adjusted model is a pre-specified secondary analysis that qualifies, rather than reverses, that result. Edit size is not a nuisance variable that can be removed without cost: a global colour edit and a local blur cannot be made identical, and LPIPS is one of several possible measures of their size.

**Colour specificity is mostly emotion-driven.** The exploratory analysis shows that colour reliance is larger for viewers who cite colour, but most of that difference is explained by the emotions those viewers choose. Because the edited image is the same for every viewer of a painting, the contrast cannot isolate the act of citing colour; it shows that viewers who name colour tend to report emotions that the model ties to colour, mainly through how much colour a painting has rather than through specific hues. This analysis was defined after the frozen results and should be read as a description that generates hypotheses.

**Implications for emotion classifiers as judges.** Affective image editing methods are often evaluated by asking an emotion classifier whether the edited image now evokes the target emotion [@guo2026iecla]. Our results suggest that such judges respond to the cues viewers name, but with encoder-specific weights: a CLIP-based judge will reward colour changes strongly, a SigLIP 2-based judge will weight depicted content more. Reporting the encoder behind a judge, and testing its cue reliance with matched controls as done here, would make such evaluations easier to interpret.

# 6 Limitations

- **One dataset.** All results come from one 20,000-artwork subset of ArtEmis [CONFIRM VERSION: v1.0 assumed], with WikiArt paintings and English explanations.
- **Linear probes on frozen encoders.** The models tested are linear probes; fine-tuned or generative models may rely on cues differently.
- **Three cue types.** Only colour/light, content and face/body are tested. Style and form, and references beyond the image, were tagged but not edited.
- **LLM tags.** Group membership comes from LLM tags. FACE_BODY is over-predicted (precision 0.415); the face-word subset (S2) and faces inside the cited figure (S3) address this and leave the face gap essentially unchanged.
- **Localisable content only.** The content group is limited to cues SAM 3 can localise; abstract or scene-level content ("scene", "life") drops out.
- **Blob controls.** 3,071 of 5,702 content annotations use area-matched blob controls. In the mask check, the first control lay on the same kind of object as the cited one in 8 of 50 rows (all blob controls), which may bias those gaps towards zero; only the first of the controls was checked.
- **Colour controls.** Blur and noise were used as colour controls, instead of brightness, because brightness is part of the colour/light cue; other controls could give different colour gaps.
- **Numerical noise.** The encoders run in half precision, and probabilities vary by up to 10^−3^ with the composition of the encoding batch; this is small relative to the primary gaps but not to the adjusted exploratory effects.
- **Stated reasons are not causes.** The gap measures alignment with what viewers say, not the psychological cause of their emotion.
- **Mask quality check after the statistics.** The manual mask check was done after the statistics were run, on 50 content rows.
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
