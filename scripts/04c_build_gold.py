"""
Week 1, step 4c: build data/annotation/gold_300.csv from the adjudicated, checksummed backup of the annotator sheets.

  python scripts/04c_build_gold.py --backup data/annotation/backup_2026-11-29_adjudicated_v2 \
      --dev-ids data/annotation/PROMPT_FROZEN.txt --out data/annotation/gold_300.csv

- gold_<LABEL> is the agreed A/B value (1/0). If a held-out item still disagrees on any label, the script stops.
  For a dev item that still disagrees, all six gold cells are left blank (dev items are not scored).
- A_noun_phrase / B_noun_phrase are copied raw, with two exceptions:
  * rows whose gold labels have neither CONTENT nor FACE_BODY get blank noun phrases (ignored);
  * B's blank noun phrases on T169 and T212 are written as "empty" (decision of 29 Nov 2026; the sheet is not edited).
- Never writes the annotator sheets. Does not compute kappa.
"""
import argparse
import hashlib
import os
import re
import sys

import pandas as pd

LABELS = ["COLOUR_LIGHT", "CONTENT", "FACE_BODY", "STYLE_FORM", "BEYOND", "UNCLEAR"]
BLANK_AS_EMPTY = {"B": {"T169", "T212"}}   # CONTENT added during adjudication without a noun phrase
NP_BLANK = {"", "-", "–", "—", "--"}


def verify_checksums(folder):
    with open(os.path.join(folder, "CHECKSUMS.txt")) as f:
        for line in f:
            digest, name = line.split()
            path = os.path.join(folder, name)
            if not os.path.exists(path):
                continue   # e.g. gold_300.csv itself, appended after it is built
            with open(path, "rb") as g:
                if hashlib.sha256(g.read()).hexdigest() != digest:
                    sys.exit(f"Checksum mismatch for {name} in {folder}")


def dev_ids(path):
    """The 50 IDs under 'Prompt development items' in PROMPT_FROZEN.txt, or every T### in a plain list."""
    text = open(path).read()
    if "Prompt development items" in text:
        text = text.split("Prompt development items")[1].split("Batch size")[0]
    return set(re.findall(r"\bT\d{3}\b", text))


def load(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("item_id")
    for l in LABELS:
        d[l] = (d[l].str.strip() == "1").astype(int)
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backup", required=True)
    p.add_argument("--dev-ids", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    verify_checksums(a.backup)
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; move it aside first")
    dev = dev_ids(a.dev_ids)
    if len(dev) != 50:
        sys.exit(f"expected 50 dev IDs, found {len(dev)}")
    A = load(os.path.join(a.backup, "annotator_A.csv"))
    B = load(os.path.join(a.backup, "annotator_B.csv"))
    if set(A.index) != set(B.index) or len(A) != 300:
        sys.exit("A and B must have the same 300 item IDs")
    B = B.loc[A.index]
    for c in ["phase", "emotion", "explanation"]:
        if not (A[c] == B[c]).all():
            sys.exit(f"A and B differ in column {c}")

    dis = (A[LABELS] != B[LABELS]).any(axis=1)
    held_dis = sorted(i for i in A.index[dis] if i not in dev)
    if held_dis:
        sys.exit(f"held-out items still disagree: {held_dis}")

    rows, log = [], {"dev_unresolved": [], "np_ignored": [], "blank_read_as_empty": []}
    for i in sorted(A.index):
        r = {"item_id": i, "phase": A.at[i, "phase"], "emotion": A.at[i, "emotion"],
             "explanation": A.at[i, "explanation"], "is_dev": int(i in dev)}
        if dis[i]:
            log["dev_unresolved"].append(i)
            r.update({f"gold_{l}": "" for l in LABELS})
            needs_np = bool(A.at[i, "CONTENT"] or A.at[i, "FACE_BODY"] or B.at[i, "CONTENT"] or B.at[i, "FACE_BODY"])
        else:
            r.update({f"gold_{l}": int(A.at[i, l]) for l in LABELS})
            needs_np = bool(A.at[i, "CONTENT"] or A.at[i, "FACE_BODY"])
        for who, S in (("A", A), ("B", B)):
            v = S.at[i, "noun_phrase"]
            if not needs_np:
                if v.strip():
                    log["np_ignored"].append(f"{who}:{i}")
                v = ""
            elif i in BLANK_AS_EMPTY.get(who, set()) and v.strip() in NP_BLANK:
                log["blank_read_as_empty"].append(f"{who}:{i}")
                v = "empty"
            elif v.strip() in NP_BLANK:
                sys.exit(f"{who} {i}: CONTENT/FACE_BODY with a blank noun phrase not covered by BLANK_AS_EMPTY")
            r[f"{who}_noun_phrase"] = v
        rows.append(r)
    cols = ["item_id", "phase", "emotion", "explanation", "is_dev"] + [f"gold_{l}" for l in LABELS] + \
           ["A_noun_phrase", "B_noun_phrase"]
    pd.DataFrame(rows, columns=cols).to_csv(a.out, index=False)
    print(f"{len(rows)} rows -> {a.out}; held-out {sum(1 for r in rows if not r['is_dev'])}")
    for k, v in log.items():
        print(f"{k} ({len(v)}): {' '.join(v)}")


if __name__ == "__main__":
    main()
