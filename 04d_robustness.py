"""
Robustness check: LLM vs gold on items where A and B agreed independently (26 Nov frozen originals),
next to the full held-out evaluation; plus how often gold equals the AI-assistant suggestions.

  python 04d_robustness.py --out tagging/robustness_independent_agreement.csv

Reads only: tagging/frozen/annotator_{A,B}_original.csv, tagging/gold_300.csv, tagging/llm_on_sample.csv,
tagging/PROMPT_FROZEN.txt, the archived suggestions CSV and the review app's progress DB (read-only).
"""
import argparse
import importlib.util
import os
import re
import sqlite3
import sys

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

spec = importlib.util.spec_from_file_location("agreement", os.path.join(os.path.dirname(__file__), "04_agreement.py"))
agr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agr)
LABELS, to01, kappa = agr.LABELS, agr.to01, agr.kappa
ANALYSED = ["COLOUR_LIGHT", "CONTENT", "FACE_BODY"]
T = "tagging/"
SUGG = T + "archive/claude_suggestions_2026-11-28/gold_to_adjudicate_with_suggestions.csv"
DB = "_archive/2026-11-30/annotation_review_app/review_progress.sqlite3"


def dev_ids():
    t = open(T + "PROMPT_FROZEN.txt").read().split("Prompt development items")[1].split("Batch size")[0]
    ids = set(re.findall(r"\bT\d{3}\b", t))
    assert len(ids) == 50
    return ids


def score(g, l):
    p, r, f, _ = precision_recall_fscore_support(g, l, average="binary", zero_division=0)
    return {"n": len(g), "precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3), "kappa": round(kappa(g, l), 3)}


def label_set(s):
    return frozenset(x.strip() for x in str(s).split(";") if x.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists")
    dev = dev_ids()
    G = pd.read_csv(T + "gold_300.csv", dtype=str).set_index("item_id")
    L = pd.read_csv(T + "llm_on_sample.csv", dtype=str).set_index("item_id")
    OA = pd.read_csv(T + "frozen/annotator_A_original.csv", dtype=str).set_index("item_id")
    OB = pd.read_csv(T + "frozen/annotator_B_original.csv", dtype=str).set_index("item_id")
    held = [i for i in G.index if i not in dev]
    assert len(held) == 250

    rows = []
    for lab in LABELS:
        g, l = to01(G.loc[held, f"gold_{lab}"]), to01(L.loc[held, f"llm_{lab}"])
        oa, ob = to01(OA.loc[held, lab]), to01(OB.loc[held, lab])
        ind = oa.index[oa == ob]
        changed = sorted(i for i in ind if g[i] != oa[i])
        full, sub = score(g, l), score(g.loc[ind], l.loc[ind])
        rows.append({"section": "llm_vs_gold", "label": lab,
                     **{f"{k}_full": v for k, v in full.items()}, **{f"{k}_indep": v for k, v in sub.items()},
                     "f1_diff_indep_minus_full": round(sub["f1"] - full["f1"], 3),
                     "n_gold_differs_from_frozen_agreed": len(changed), "gold_differs_items": " ".join(changed)})
    res = pd.DataFrame(rows)
    m = res[res.label.isin(ANALYSED)]
    rows.append({"section": "llm_vs_gold", "label": "MACRO_F1_colour_content_face",
                 "f1_full": round(m.f1_full.mean(), 3), "f1_indep": round(m.f1_indep.mean(), 3),
                 "f1_diff_indep_minus_full": round(m.f1_indep.mean() - m.f1_full.mean(), 3)})

    # gold vs AI-assistant suggestions on the items in the review app's DB
    S = pd.read_csv(SUGG, dtype=str, keep_default_na=False).set_index("item_id")
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    db_ids = [r[0] for r in con.execute("SELECT item_id FROM decisions")]
    con.close()
    items = [i for i in db_ids if G.loc[i, [f"gold_{x}" for x in LABELS]].notna().all()]
    skipped = sorted(set(db_ids) - set(items))
    gold_set = {i: frozenset(x for x in LABELS if G.at[i, f"gold_{x}"] == "1") for i in items}
    sugg_set = {i: label_set(S.at[i, "suggested_labels"]) for i in items}
    held_items = [i for i in items if i not in dev]
    for scope, ids in (("all_db_items", items), ("heldout_db_items", held_items)):
        rows.append({"section": "gold_vs_suggestion", "label": "ALL_LABELS_EXACT_SET", "scope": scope, "n": len(ids),
                     "agree": sum(gold_set[i] == sugg_set[i] for i in ids),
                     "rate": round(sum(gold_set[i] == sugg_set[i] for i in ids) / len(ids), 3),
                     "note": f"skipped (gold blank): {' '.join(skipped)}" if skipped and scope == "all_db_items" else ""})
        for lab in LABELS:
            ag = sum((lab in gold_set[i]) == (lab in sugg_set[i]) for i in ids)
            rows.append({"section": "gold_vs_suggestion", "label": lab, "scope": scope, "n": len(ids),
                         "agree": ag, "rate": round(ag / len(ids), 3)})
    out = pd.DataFrame(rows)
    for c in ["n_full", "n_indep", "n_gold_differs_from_frozen_agreed", "n", "agree"]:
        out[c] = out[c].astype("Int64")
    out.to_csv(a.out, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(out[out.section == "llm_vs_gold"].drop(columns=[c for c in out.columns if c in ("section", "scope", "agree", "rate", "note")]).to_string(index=False))
    print(out[out.section == "gold_vs_suggestion"][["label", "scope", "n", "agree", "rate", "note"]].to_string(index=False))


if __name__ == "__main__":
    main()
