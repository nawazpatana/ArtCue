"""Synthetic gaps.csv + masks_index.csv with planted effects (same generator as the 30 Nov test of 08).

Planted population mean gaps (default): colour 0.0, content +0.03, face +0.02, identical for both
variants and all encoders; artwork random effect sd 0.02, annotation noise sd 0.04; 5 NaN gaps.
"""
import os

import numpy as np
import pandas as pd

EMO = ["amusement", "awe", "contentment", "excitement", "anger", "disgust", "fear", "sadness", "something else"]
ENC = ["clip_b32", "clip_l14", "siglip2"]
VAR = {"colour": ["desat", "huerot"], "content": ["blur", "meanfill"], "face": ["blur", "meanfill"]}
DEFAULT_EFFECTS = {"colour": 0.0, "content": 0.03, "face": 0.02}


def make(out_dir: str, seed: int, effects: dict | None = None, n_artworks: int = 300) -> tuple[str, str]:
    eff = effects or DEFAULT_EFFECTS
    rng = np.random.default_rng(seed)
    rows, mrows, ann = [], [], 0
    for a in range(n_artworks):
        aid = f"art_{a:03d}"
        u = rng.normal(0, 0.02)
        for _ in range(rng.integers(1, 5)):
            emo, ent = rng.choice(EMO), rng.uniform(0.5, 2.0)
            cues = [c for c, p in (("colour", 0.5), ("content", 0.6), ("face", 0.3)) if rng.random() < p] or ["content"]
            fw = bool(rng.random() < 0.4)
            for cue in cues:
                mode = (rng.choice(["matched", "relaxed_position", "insufficient"], p=[0.8, 0.15, 0.05])
                        if cue != "colour" else "x")
                matched = bool(mode != "insufficient") if cue != "colour" else bool(rng.random() < 0.9)
                if cue == "face":
                    mrows.append(dict(ann_id=ann, artwork_id=aid, cue="face",
                                      mode=rng.choice(["faces_in_cited_figure", "all_faces_no_figure_named"])))
                for v in VAR[cue]:
                    for enc in ENC:
                        gap = eff[cue] + u + rng.normal(0, 0.04)
                        p0 = rng.uniform(0.15, 0.6)
                        pc = p0 - 0.01 - max(gap, 0) / 2
                        r = dict(encoder=enc, ann_id=ann, artwork_id=aid, emotion=emo, cue=cue, variant=v,
                                 mask_key="" if cue == "colour" else f"cited_{cue}_{ann}", p_orig=p0, p_cited=pc,
                                 p_ctrl_mean=pc + gap, n_ctrl=2 if cue == "colour" else 5, ctrl_mode=mode,
                                 ctrl_matched=matched, gap=gap, lpips_cited=rng.uniform(0.05, 0.4),
                                 lpips_ctrl_mean=rng.uniform(0.05, 0.4), area_frac=rng.uniform(0.02, 0.5),
                                 face_word=fw, emotion_entropy=ent, pred_orig=rng.choice(EMO))
                        if cue == "colour":
                            r["gap_blur_only"] = gap + rng.normal(0, 0.01)
                            r["gap_noise_only"] = gap + rng.normal(0, 0.01)
                        rows.append(r)
            ann += 1
    G = pd.DataFrame(rows)
    G.loc[G.sample(5, random_state=seed).index, "gap"] = np.nan
    os.makedirs(out_dir, exist_ok=True)
    gp, mp = os.path.join(out_dir, "gaps.csv"), os.path.join(out_dir, "masks_index.csv")
    G.to_csv(gp, index=False)
    pd.DataFrame(mrows).to_csv(mp, index=False)
    return gp, mp
