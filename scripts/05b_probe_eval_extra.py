"""
Week 2, step 5b: extra read-only evaluation views (no training, no GPU, no data changes).

What it does
  1. Leave-one-out human accuracy on the test split (keep == True, all nine emotions,
     artworks with >= 4 kept annotations). Each annotation's emotion is compared with the
     plurality emotion of the other annotations of the same artwork:
       - tie-aware: correct if it equals any emotion tied for first among the others;
       - strict: ties among the others broken uniformly at random (seeded).
     Reported as the mean over annotations and the mean over artworks (per-artwork mean first).
  2. Probe accuracy on the 3,000 test artworks from the saved full-run features and probes:
       (a) tie-aware: correct if the predicted emotion is any emotion tied for the top count;
       (b) accuracy on artworks without a top-count tie (n reported);
       (c) the existing accuracy as computed in 05 (argmax of the soft target, so ties go to
           the first emotion in canonical order), for reference against probe_metrics.csv.
     The prior baseline from 05 (train-set mean distribution) is included for context.

Inputs
  data/processed/annotations_clean.csv, data/processed/artworks.csv,
  results/features/<encoder>.npz, results/probes/<encoder>.pt, results/probe_metrics.csv
Outputs
  results/human_loo.json, results/probe_eval_extra.csv

Example
  python scripts/05b_probe_eval_extra.py
"""
import os

import numpy as np
import pandas as pd

from artcue import common as C
from artcue import paths

MIN_ANN = 4
K = len(C.EMOTIONS)


def test_counts(ann: pd.DataFrame, ids: list[str]) -> np.ndarray:
    """Kept-annotation emotion counts [n_artworks, 9], same construction as 05's soft targets."""
    a = ann[ann["keep"]]
    return (a.groupby(["artwork_id", "emotion"]).size().unstack(fill_value=0)
            .reindex(columns=C.EMOTIONS, fill_value=0).reindex(ids, fill_value=0)).to_numpy(np.int64)


def human_loo(ann: pd.DataFrame) -> dict:
    a = ann[(ann["split"] == "test") & ann["keep"]].copy()
    a["e"] = a["emotion"].map(C.EMO_INDEX)
    assert a["e"].notna().all(), "unknown emotion label"
    rng = np.random.default_rng(C.SEED)
    per_art_aware, per_art_strict, all_aware, all_strict = [], [], [], []
    n_tied_others = 0
    n_total = a["artwork_id"].nunique()
    for _, g in a.groupby("artwork_id", sort=True):
        e = g["e"].to_numpy(int)
        if len(e) < MIN_ANN:
            continue
        c = np.bincount(e, minlength=K)
        aware, strict = [], []
        for x in e:
            o = c.copy(); o[x] -= 1
            top = np.flatnonzero(o == o.max())
            n_tied_others += len(top) > 1
            aware.append(x in top)
            strict.append(x == rng.choice(top))
        all_aware += aware; all_strict += strict
        per_art_aware.append(np.mean(aware)); per_art_strict.append(np.mean(strict))
    return {
        "description": "Leave-one-out human accuracy, test split, keep == True, 9 emotions. Each annotation "
                       "compared with the plurality emotion of the artwork's other kept annotations. "
                       "tie_aware: correct if it equals any emotion tied for first among the others. "
                       "strict: ties broken uniformly at random (numpy default_rng, seed below).",
        "source": os.path.relpath(paths.ANNOTATIONS, paths.ROOT),
        "seed": C.SEED, "min_annotations": MIN_ANN,
        "n_test_artworks": int(n_total), "n_artworks": len(per_art_aware), "n_annotations": len(all_aware),
        "share_of_annotations_with_tied_others": n_tied_others / len(all_aware),
        "tie_aware": {"mean_over_annotations": float(np.mean(all_aware)),
                      "mean_over_artworks": float(np.mean(per_art_aware))},
        "strict_random_tiebreak": {"mean_over_annotations": float(np.mean(all_strict)),
                                   "mean_over_artworks": float(np.mean(per_art_strict))},
    }


def probe_rows(ann: pd.DataFrame) -> pd.DataFrame:
    art = pd.read_csv(paths.ARTWORKS)
    art = art[~art["drop_artwork"]].sort_values(["split", "artwork_id"]).reset_index(drop=True)
    ids = art["artwork_id"].tolist()
    counts = test_counts(ann, ids)
    m_test = (art["split"] == "test").to_numpy()
    m_train = (art["split"] == "train").to_numpy()
    Ct = counts[m_test]
    is_top = Ct == Ct.max(1, keepdims=True)
    untied = is_top.sum(1) == 1
    Y = counts / counts.sum(1, keepdims=True)
    ref = pd.read_csv(os.path.join(paths.RESULTS, "probe_metrics.csv"))

    def row(name, P):
        yp = P.argmax(1)
        r = ref[(ref.encoder == name) & (ref.split == "test")]
        acc = float((yp == Y[m_test].argmax(1)).mean())
        return {"encoder": name, "n_test_artworks": int(m_test.sum()),
                "acc_tie_aware": round(float(is_top[np.arange(len(yp)), yp].mean()), 4),
                "n_untied": int(untied.sum()), "n_tied": int((~untied).sum()),
                "acc_untied": round(float((yp[untied] == Ct[untied].argmax(1)).mean()), 4),
                "acc_existing": round(acc, 4),
                "acc_probe_metrics_csv": float(r["accuracy"].iloc[0]) if len(r) else None}

    rows = []
    for name in C.ENCODERS:
        z = np.load(os.path.join(paths.FEATURES_DIR, f"{name}.npz"), allow_pickle=True)
        assert list(z["artwork_id"]) == ids, f"{name}: feature file does not match artworks"
        W, b, meta = C.load_probe(name)
        assert meta.get("limit") is None, f"{name}: probe is not from the full run"
        rows.append(row(name, C.probe_probs(z["features"][m_test], W, b)))
    prior = Y[m_train].mean(0, keepdims=True)
    rows.append(row("prior_baseline", np.repeat(prior, m_test.sum(), 0)))
    out = pd.DataFrame(rows)
    out["matches_probe_metrics_csv"] = (out["acc_existing"] - out["acc_probe_metrics_csv"]).abs() < 1e-4
    return out


def main():
    ann = pd.read_csv(paths.ANNOTATIONS, usecols=["split", "artwork_id", "emotion", "keep"])
    loo = human_loo(ann)
    C.write_json(os.path.join(paths.RESULTS, "human_loo.json"), loo)
    print(pd.Series({k: v for k, v in loo.items() if k != "description"}).to_string())
    res = probe_rows(ann)
    res.to_csv(os.path.join(paths.RESULTS, "probe_eval_extra.csv"), index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
