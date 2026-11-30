"""
Week 1, step 2: draw the 300 explanations for hand tagging and make one sheet per annotator.

- samples from the TEST split, cleaned rows only, "something else" excluded
- stratified by emotion (proportional, with a minimum per emotion)
- the first 30 rows are the shared pilot, in the same order for both annotators;
  the remaining rows are shuffled differently for each annotator
- the sheets show only the emotion and the explanation (no image, as the codebook says)

Outputs (in --out-dir)
  annotator_A.csv, annotator_B.csv   sheets to fill in (1 = label applies, blank = not)
  sample_key.csv                      item_id -> row in annotations_clean.csv

Example
  python scripts/02_sample_for_tagging.py --clean data/processed/annotations_clean.csv --out-dir data/annotation/
"""
import argparse
import os

import numpy as np
import pandas as pd

LABELS = ["COLOUR_LIGHT", "CONTENT", "FACE_BODY", "STYLE_FORM", "BEYOND", "UNCLEAR"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--clean", required=True, help="annotations_clean.csv from step 1")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--pilot", type=int, default=30)
    p.add_argument("--min-per-emotion", type=int, default=15)
    p.add_argument("--split-col", default="split")
    p.add_argument("--test-name", default="test")
    p.add_argument("--emotion-col", default="emotion")
    p.add_argument("--text-col", default="utterance")
    p.add_argument("--seed", type=int, default=13)
    return p.parse_args()


def allocate(counts, n, minimum):
    """Proportional allocation with a floor per stratum, never more than a stratum holds."""
    alloc = {k: min(c, minimum) for k, c in counts.items()}
    left = n - sum(alloc.values())
    if left < 0:
        raise SystemExit("--min-per-emotion is too large for --n")
    rest = {k: counts[k] - alloc[k] for k in counts}
    total_rest = sum(rest.values())
    if total_rest:
        extra = {k: int(np.floor(left * rest[k] / total_rest)) for k in counts}
        for k in counts:
            alloc[k] += min(extra[k], rest[k])
    # hand out any remainder to the largest strata with room
    shortfall = n - sum(alloc.values())
    for k in sorted(counts, key=lambda k: counts[k] - alloc[k], reverse=True):
        if shortfall <= 0:
            break
        if counts[k] > alloc[k]:
            alloc[k] += 1
            shortfall -= 1
    return alloc


def main():
    a = parse_args()
    rng = np.random.default_rng(a.seed)
    df = pd.read_csv(a.clean)
    df["row_id"] = np.arange(len(df))
    pool = df[(df[a.split_col].astype(str).str.lower() == a.test_name) & df["in_cue_analysis"]]
    if len(pool) < a.n:
        raise SystemExit(f"Only {len(pool)} usable test rows; lower --n")

    counts = pool[a.emotion_col].value_counts().to_dict()
    alloc = allocate(counts, a.n, a.min_per_emotion)
    parts = [pool[pool[a.emotion_col] == e].sample(k, random_state=int(rng.integers(1e9)))
             for e, k in alloc.items() if k > 0]
    sample = pd.concat(parts).sample(frac=1, random_state=a.seed).reset_index(drop=True)
    sample["item_id"] = [f"T{i:03d}" for i in range(1, len(sample) + 1)]

    pilot = sample.iloc[:a.pilot]
    main_part = sample.iloc[a.pilot:]
    os.makedirs(a.out_dir, exist_ok=True)

    def sheet(order_seed):
        body = main_part.sample(frac=1, random_state=order_seed)
        s = pd.concat([pilot, body])[["item_id", a.emotion_col, a.text_col]].copy()
        s.columns = ["item_id", "emotion", "explanation"]
        s.insert(1, "phase", ["pilot"] * len(pilot) + ["main"] * len(body))
        for lab in LABELS:
            s[lab] = ""
        s["noun_phrase"] = ""
        s["notes"] = ""
        return s

    sheet(a.seed + 1).to_csv(os.path.join(a.out_dir, "annotator_A.csv"), index=False)
    sheet(a.seed + 2).to_csv(os.path.join(a.out_dir, "annotator_B.csv"), index=False)
    sample[["item_id", "row_id", "artwork_id", a.emotion_col, a.text_col]].to_csv(
        os.path.join(a.out_dir, "sample_key.csv"), index=False)

    print(f"Sampled {len(sample)} explanations ({len(pilot)} pilot).")
    print(sample[a.emotion_col].value_counts().to_string())


if __name__ == "__main__":
    main()
