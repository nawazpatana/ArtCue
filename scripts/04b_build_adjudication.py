"""
Week 1, step 4b: build the adjudication sheet from a checksummed backup of the annotator sheets.

  python scripts/04b_build_adjudication.py --backup data/annotation/backup_2026-11-29 --out data/annotation/gold_to_adjudicate.csv

- Reads only the backup (verifies its CHECKSUMS.txt first); never writes the annotator sheets.
- Noun phrases "empty", "Empty", "-" and whitespace-only are read as blank.
- Noun phrases are compared after normalisation: lowercase, trim (and collapse inner spaces),
  "," and ";" as the same separator, item order ignored, a leading "the"/"a" dropped per item,
  empty items dropped. The raw A and B values are written to the output unchanged.
- Rows are kept when the label sets differ or the normalised noun phrases differ.
- Does not compute kappa. Reliability is reported from data/annotation/frozen/ only.
"""
import argparse
import hashlib
import os
import re
import sys

import pandas as pd

LABELS = ["COLOUR_LIGHT", "CONTENT", "FACE_BODY", "STYLE_FORM", "BEYOND", "UNCLEAR"]
BLANK_NP = {"", "empty", "-"}
OUT_COLS = ["item_id", "phase", "emotion", "explanation", "differs_on", "labels_in_dispute",
            "A_labels", "B_labels", "A_noun_phrase", "B_noun_phrase", "A_notes", "B_notes",
            "final_labels", "final_noun_phrase"]


def verify_checksums(folder):
    with open(os.path.join(folder, "CHECKSUMS.txt")) as f:
        for line in f:
            digest, name = line.split()
            with open(os.path.join(folder, name), "rb") as g:
                if hashlib.sha256(g.read()).hexdigest() != digest:
                    sys.exit(f"Checksum mismatch for {name} in {folder}")


def to01(s):
    return s.fillna("").astype(str).str.strip().str.lower().isin(["1", "1.0", "x", "y", "yes", "true"]).astype(int)


def np_blank(v):
    return str(v).strip().lower() in BLANK_NP


def np_norm(v):
    """Normalised noun phrase as a sorted tuple of items."""
    if np_blank(v):
        return ()
    items = []
    for part in re.split(r"[;,]", str(v).lower()):
        part = re.sub(r"\s+", " ", part).strip()
        part = re.sub(r"^(the|a)\s+", "", part)
        if part:
            items.append(part)
    return tuple(sorted(items))


def label_str(row):
    return "; ".join(l for l in LABELS if row[l] == 1)


def load(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("item_id")
    for l in LABELS:
        d[l] = to01(d[l])
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backup", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    verify_checksums(args.backup)
    A = load(os.path.join(args.backup, "annotator_A.csv"))
    B = load(os.path.join(args.backup, "annotator_B.csv"))
    if set(A.index) != set(B.index) or len(A) != len(B):
        sys.exit("A and B do not have the same item IDs")
    for c in ["phase", "emotion", "explanation"]:
        if not (A[c] == B.loc[A.index, c]).all():
            sys.exit(f"A and B differ in column {c}")
    if os.path.exists(args.out):
        sys.exit(f"{args.out} exists; move it aside first")

    rows, stats = [], {"labels_only": 0, "np_only": 0, "both": 0, "np_raw_diff_removed_by_norm": 0}
    for i in sorted(A.index):
        a, b = A.loc[i], B.loc[i]
        dis = [l for l in LABELS if a[l] != b[l]]
        raw_np_diff = a["noun_phrase"] != b["noun_phrase"]
        np_diff = np_norm(a["noun_phrase"]) != np_norm(b["noun_phrase"])
        if raw_np_diff and not np_diff:
            stats["np_raw_diff_removed_by_norm"] += 1
        if not dis and not np_diff:
            continue
        stats["both" if dis and np_diff else "labels_only" if dis else "np_only"] += 1
        rows.append({"item_id": i, "phase": a["phase"], "emotion": a["emotion"], "explanation": a["explanation"],
                     "differs_on": "; ".join((["labels"] if dis else []) + (["noun_phrase"] if np_diff else [])),
                     "labels_in_dispute": "; ".join(dis), "A_labels": label_str(a), "B_labels": label_str(b),
                     "A_noun_phrase": a["noun_phrase"], "B_noun_phrase": b["noun_phrase"],
                     "A_notes": a["notes"], "B_notes": b["notes"], "final_labels": "", "final_noun_phrase": ""})
    pd.DataFrame(rows, columns=OUT_COLS).to_csv(args.out, index=False)
    print(f"{len(rows)} rows -> {args.out}")
    print(stats)


if __name__ == "__main__":
    main()
