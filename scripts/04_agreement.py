"""
Week 1, step 4: agreement checks.

Mode 1 - human vs human (after both annotators finish):
  python scripts/04_agreement.py humans --a data/annotation/annotator_A.csv --b data/annotation/annotator_B.csv --out-dir data/annotation/
  -> Cohen's kappa per label (pilot and main pass separately)
  -> gold_to_adjudicate.csv: both answers side by side, disagreements first; fill the gold_<LABEL> columns together

Mode 2 - LLM vs gold (after adjudication and step 3 on the same items):
  python scripts/04_agreement.py llm --gold data/annotation/gold_to_adjudicate.csv --llm data/annotation/llm_on_sample.csv --out-dir data/annotation/
  -> precision, recall, F1 and kappa per label, plus a list of the LLM's errors
"""
import argparse
import json
import os
import re

import pandas as pd
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support

LABELS = ["COLOUR_LIGHT", "CONTENT", "FACE_BODY", "STYLE_FORM", "BEYOND", "UNCLEAR"]


def to01(s):
    """Turn sheet cells ('1', 'x', 'yes', 1.0, blank) into 0/1."""
    return s.fillna("").astype(str).str.strip().str.lower().isin(["1", "1.0", "x", "y", "yes", "true"]).astype(int)


def kappa(a, b):
    if a.nunique() == 1 and b.nunique() == 1:
        return float("nan") if a.iloc[0] != b.iloc[0] else 1.0
    return float(cohen_kappa_score(a, b))


def humans(args):
    A = pd.read_csv(args.a, dtype=str).set_index("item_id")
    B = pd.read_csv(args.b, dtype=str).set_index("item_id")
    common = A.index.intersection(B.index)
    if len(common) != len(A) or len(common) != len(B):
        print(f"WARNING: sheets share {len(common)} items (A has {len(A)}, B has {len(B)})")
    A, B = A.loc[common], B.loc[common]

    rows = []
    for phase in ["pilot", "main", "all"]:
        mask = (A["phase"] == phase) if phase != "all" else pd.Series(True, index=A.index)
        for lab in LABELS:
            a, b = to01(A.loc[mask, lab]), to01(B.loc[mask, lab])
            rows.append({"phase": phase, "label": lab, "n": int(mask.sum()),
                         "prevalence_A": round(a.mean(), 3), "prevalence_B": round(b.mean(), 3),
                         "percent_agree": round((a == b).mean(), 3), "kappa": round(kappa(a, b), 3)})
    res = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    res.to_csv(os.path.join(args.out_dir, "kappa_humans.csv"), index=False)
    print(res[res["phase"] == "main"].to_string(index=False))
    low = res[(res["phase"] == "main") & (res["kappa"] < 0.6)]["label"].tolist()
    if low:
        print(f"\nLabels under 0.6 on the main pass: {low} -> clarify the rule and re-tag these labels.")

    # adjudication sheet
    adj = pd.DataFrame(index=common)
    adj["emotion"] = A["emotion"]
    adj["explanation"] = A["explanation"]
    n_dis = pd.Series(0, index=common)
    for lab in LABELS:
        a, b = to01(A[lab]), to01(B[lab])
        adj[f"A_{lab}"], adj[f"B_{lab}"] = a, b
        adj[f"gold_{lab}"] = a.where(a == b, other=pd.NA)  # pre-filled where they agree
        n_dis += (a != b).astype(int)
    adj["A_noun_phrase"] = A["noun_phrase"]
    adj["B_noun_phrase"] = B["noun_phrase"]
    adj["gold_noun_phrase"] = A["noun_phrase"].where(A["noun_phrase"].fillna("") == B["noun_phrase"].fillna(""))
    adj["n_disagreements"] = n_dis
    adj = adj.sort_values("n_disagreements", ascending=False)
    adj.to_csv(os.path.join(args.out_dir, "gold_to_adjudicate.csv"))
    print(f"\n{int((n_dis > 0).sum())} items need adjudication -> gold_to_adjudicate.csv "
          f"(fill the empty gold_ cells together)")


def read_ids(path):
    """Item IDs from a file: one per line, or anywhere in the text as T###."""
    import re
    with open(path) as f:
        return sorted(set(re.findall(r"\bT\d{3}\b", f.read())))


def llm(args):
    G = pd.read_csv(args.gold, dtype=str).set_index("item_id")
    L = pd.read_csv(args.llm, dtype=str).set_index("item_id")
    common = G.index.intersection(L.index)
    G, L = G.loc[common], L.loc[common]
    tag = "all"
    if args.exclude_ids:
        dev = set(read_ids(args.exclude_ids))
        keep = [i for i in G.index if i not in dev]
        print(f"Held-out evaluation: excluding {len(G) - len(keep)} prompt-development items, "
              f"scoring {len(keep)}.")
        G, L = G.loc[keep], L.loc[keep]
        common = G.index
        tag = "heldout"
    missing = {lab: int(G[f"gold_{lab}"].isna().sum()) for lab in LABELS}
    if any(missing.values()):
        raise SystemExit(f"Some gold cells are still empty: {missing}. Finish adjudication first.")

    rows, errors = [], []
    for lab in LABELS:
        g, l = to01(G[f"gold_{lab}"]), to01(L[f"llm_{lab}"])
        p, r, f, _ = precision_recall_fscore_support(g, l, average="binary", zero_division=0)
        rows.append({"label": lab, "n": len(g), "gold_prevalence": round(g.mean(), 3),
                     "llm_prevalence": round(l.mean(), 3), "precision": round(p, 3),
                     "recall": round(r, 3), "f1": round(f, 3), "kappa": round(kappa(g, l), 3)})
        for iid in g.index[g != l]:
            errors.append({"item_id": iid, "label": lab, "gold": int(g[iid]), "llm": int(l[iid]),
                           "explanation": G.loc[iid, "explanation"]})
    res = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    res.to_csv(os.path.join(args.out_dir, f"llm_vs_gold_{tag}.csv"), index=False)
    pd.DataFrame(errors).to_csv(os.path.join(args.out_dir, f"llm_errors_{tag}.csv"), index=False)
    macro = res[res["label"].isin(["COLOUR_LIGHT", "CONTENT", "FACE_BODY"])]["f1"].mean()
    print(res.to_string(index=False))
    print(f"\nMacro F1 on the three analysed cues (colour, content, face), {tag}: {macro:.3f}")
    summary = {"macro_f1_analysed_cues": round(float(macro), 3), "n_items": int(len(common)),
               "evaluation": tag}
    if {"A_noun_phrase", "B_noun_phrase"} <= set(G.columns) and "llm_noun_phrase" in L.columns:
        summary["noun_phrase"] = np_score(G, L)
        npr = summary["noun_phrase"]
        print(f"\nNoun phrase, {tag}, items with gold CONTENT or FACE_BODY (n={npr['n']}): "
              f"exact {npr['exact_match']}/{npr['n']} = {npr['exact_rate']:.3f}, "
              f"overlap {npr['overlap_match']}/{npr['n']} = {npr['overlap_rate']:.3f}")
    with open(os.path.join(args.out_dir, f"llm_vs_gold_summary_{tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)


PRONOUN_TO_FIGURE = {"he": "man", "him": "man", "his": "man", "she": "woman", "her": "woman",
                     "they": "people", "them": "people", "their": "people"}


def np_set(v):
    """Normalised noun-phrase set: lowercase, trim, ',' and ';' as separators, order ignored, leading
    'the'/'a' dropped, a bare pronoun mapped to its figure word, 'empty' or blank -> empty set."""
    if v is None or (isinstance(v, float) and pd.isna(v)) or v is pd.NA:
        return frozenset()
    items = set()
    for part in re.split(r"[;,]", str(v).lower()):
        part = re.sub(r"\s+", " ", part).strip()
        part = re.sub(r"^(the|a)\s+", "", part)
        part = PRONOUN_TO_FIGURE.get(part, part)
        if part and part not in {"empty", "-"}:
            items.add(part)
    return frozenset(items)


def np_score(G, L):
    """LLM noun phrase vs either annotator, on items whose gold has CONTENT or FACE_BODY.
    exact: LLM set equals A's or B's set (two empty sets count as equal).
    overlap: LLM set shares at least one item with A's or B's set (empty sets never overlap)."""
    idx = G.index[(to01(G["gold_CONTENT"]) == 1) | (to01(G["gold_FACE_BODY"]) == 1)]
    exact = overlap = both_empty = 0
    for i in idx:
        llm_s, a_s, b_s = np_set(L.at[i, "llm_noun_phrase"]), np_set(G.at[i, "A_noun_phrase"]), np_set(G.at[i, "B_noun_phrase"])
        if llm_s in (a_s, b_s):
            exact += 1
            both_empty += int(not llm_s)
        if (llm_s & a_s) or (llm_s & b_s):
            overlap += 1
    n = len(idx)
    return {"n": n, "exact_match": exact, "exact_rate": round(exact / n, 3) if n else None,
            "exact_match_both_empty": both_empty,
            "overlap_match": overlap, "overlap_rate": round(overlap / n, 3) if n else None}


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    h = sub.add_parser("humans")
    h.add_argument("--a", required=True)
    h.add_argument("--b", required=True)
    h.add_argument("--out-dir", required=True)
    m = sub.add_parser("llm")
    m.add_argument("--gold", required=True)
    m.add_argument("--llm", required=True)
    m.add_argument("--out-dir", required=True)
    m.add_argument("--exclude-ids", default=None,
                   help="file listing prompt-development item IDs (e.g. data/annotation/PROMPT_FROZEN.txt); "
                        "these are left out so the score is a held-out estimate")
    args = p.parse_args()
    humans(args) if args.mode == "humans" else llm(args)


if __name__ == "__main__":
    main()