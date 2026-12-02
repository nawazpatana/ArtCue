"""Render manuscript/main.md from manuscript/main.src.md and write manuscript/numbers_audit.csv.

Every number that comes from a study result is written in main.src.md as a placeholder {{key|fmt}}; this script
looks the key up in the source file (read-only), formats it, and records one audit row per occurrence:
section, number as written, source file, locator, value in the source, match (as written == source rounded).

Literal numbers left in the text (design constants, sample sizes stated in the method) are written as
{{lit:<text>|<source file>|<locator>|<pattern>}}: the script opens the source file and checks that <pattern>
(a regex) occurs there, so they are audited too. A final scan lists any digit left in the text outside
placeholders; anything not in the allow-list of labels (model names, H1-H3, S1-S6, section/figure/table
numbers) is reported as UNSOURCED and fails the build.

Run from the repository root with the QA venv (never .venv-gpu):
    .venv-qa/bin/python -I manuscript/tools/build_manuscript.py
Nothing outside manuscript/ is written.
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MS = ROOT / "manuscript"
R = lambda p: ROOT / p  # noqa: E731
DRAFT = "docs/ArtCue paper Method sections (draft).pdf"

# ---------------------------------------------------------------- sources (read-only)
pg = pd.read_csv(R("results/stats/primary_gaps.csv"))
h2 = pd.read_csv(R("results/stats/h2_differences.csv"))
sens = pd.read_csv(R("results/stats/sensitivity.csv"))
cs = pd.read_csv(R("results/exploratory/colour_specificity.csv"))
probe = pd.read_csv(R("results/probe_metrics.csv"))
pe = pd.read_csv(R("results/probe_eval_extra.csv"))
kap = pd.read_csv(R("data/annotation/frozen/kappa_reported.csv"))
llm = pd.read_csv(R("data/annotation/llm_vs_gold_heldout.csv"))
rob = pd.read_csv(R("data/annotation/robustness_independent_agreement.csv"))
qa = pd.read_csv(R("qa/qa_content_v2.csv"))
J = {k: json.loads(R(p).read_text()) for k, p in {
    "counts": "results/stats/counts.json", "clean": "data/processed/cleaning_report.json",
    "hc": "results/human_ceiling.json", "loo": "results/human_loo.json",
    "msum": "results/masks_summary.json", "llmsum": "data/annotation/llm_vs_gold_summary_heldout.json"}.items()}
JFILE = {"counts": "results/stats/counts.json", "clean": "data/processed/cleaning_report.json",
         "hc": "results/human_ceiling.json", "loo": "results/human_loo.json",
         "msum": "results/masks_summary.json", "llmsum": "data/annotation/llm_vs_gold_summary_heldout.json"}


def mm_txt(enc):
    """Coefficient table of results/stats/mixed_model_<enc>.txt -> {term: (coef, lo, hi, p)}."""
    out = {}
    for line in R(f"results/stats/mixed_model_{enc}.txt").read_text().splitlines():
        m = re.match(r"^(\S.*?)\s{2,}(-?[\d.e+-]+)\s+(-?[\d.e+-]+)\s+(-?[\d.e+-]+)\s+(-?[\d.e+-]+)\s*$", line)
        if m and m.group(1) not in out:
            out[m.group(1).strip()] = tuple(float(m.group(i)) for i in range(2, 6))
    return out


MM = {e: mm_txt(e) for e in ("clip_b32", "clip_l14", "siglip2")}


# ---------------------------------------------------------------- derived values (read-only recomputation of counts)
def derived():
    d = {}
    t = pd.read_csv(R("data/processed/test_cues_llm.csv"), low_memory=False)
    d["n_test_cue"] = (len(t), "data/processed/test_cues_llm.csv", "rows (all in_cue_analysis)")
    for k in ("COLOUR_LIGHT", "CONTENT", "FACE_BODY"):
        d[f"tag_{k}"] = (int((t[f"llm_{k}"] == True).sum()), "data/processed/test_cues_llm.csv", f"sum llm_{k}")  # noqa: E712
    d["colour_nearbw"] = (int(((t.llm_COLOUR_LIGHT == True) & (t.near_bw == True)).sum()),  # noqa: E712
                          "data/processed/test_cues_llm.csv", "llm_COLOUR_LIGHT & near_bw")
    fw = [w.strip().lower() for w in R("config/face_words.txt").read_text().splitlines() if w.strip() and not w.startswith("#")]
    d["n_face_words"] = (len(fw), "config/face_words.txt", "number of words")
    pat = re.compile(r"\b(?:" + "|".join(map(re.escape, fw)) + r")\b", re.I)
    f = t[t.llm_FACE_BODY == True]  # noqa: E712
    d["face_word_tagged"] = (int(f.utterance.fillna("").str.contains(pat).sum()), "data/processed/test_cues_llm.csv + config/face_words.txt", "FACE_BODY-tagged with a face word")
    gold = pd.read_csv(R("data/annotation/gold_300.csv"))
    ls = pd.read_csv(R("data/annotation/llm_on_sample.csv"))
    m = gold.merge(ls[["item_id", "llm_FACE_BODY"]], on="item_id")
    m = m[m.is_dev == 0]
    pred = (m.llm_FACE_BODY == 1) & m.explanation.str.contains(pat)
    g = m.gold_FACE_BODY == 1
    d["fw_prec"] = (float((pred & g).sum() / pred.sum()), "data/annotation/gold_300.csv + llm_on_sample.csv", "held-out FACE_BODY precision, face-word subset")
    d["fw_rec"] = (float((pred & g).sum() / g.sum()), "data/annotation/gold_300.csv + llm_on_sample.csv", "held-out FACE_BODY recall, face-word subset")
    gp = pd.read_csv(R("results/gaps/gaps.csv"))
    b = gp[gp.encoder == "clip_b32"]
    col = b[b.cue == "colour"]
    d["colour_rows"] = (len(col), "results/gaps/gaps.csv", "clip_b32 colour rows (desat + huerot)")
    d["colour_rows_desat"] = (int((col.variant == "desat").sum()), "results/gaps/gaps.csv", "clip_b32 colour desat rows")
    d["unmatched_all"] = (int((~col.ctrl_matched).sum()), "results/gaps/gaps.csv", "clip_b32 colour ctrl_matched == False")
    d["unmatched_desat"] = (int((~col[col.variant == "desat"].ctrl_matched).sum()), "results/gaps/gaps.csv", "desat ctrl_matched == False")
    d["unmatched_huerot"] = (int((~col[col.variant == "huerot"].ctrl_matched).sum()), "results/gaps/gaps.csv", "huerot ctrl_matched == False")
    rels = [abs(float(v) - r.lpips_cited) / r.lpips_cited for r in col.itertuples() for v in re.findall(r"lpips ([0-9.]+)", r.ctrl_mode)]
    d["lpips_rel_median"] = (float(np.median(rels)), "results/gaps/gaps.csv", "median |LPIPS(control)-LPIPS(cited)|/LPIPS(cited), per control, clip_b32 colour")
    ct = b[(b.cue == "content") & (b.variant == "blur") & b.gap.notna()]
    for mode in ("matched", "relaxed_position", "area_matched_blobs"):
        d[f"content_{mode}"] = (int((ct.ctrl_mode == mode).sum()), "results/gaps/gaps.csv", f"clip_b32 content/blur ctrl_mode == {mode}")
    fc = b[(b.cue == "face") & (b.variant == "blur") & b.gap.notna()]
    d["face_matched"] = (int((fc.ctrl_mode == "matched").sum()), "results/gaps/gaps.csv", "clip_b32 face/blur ctrl_mode == matched")
    prim = b[((b.cue == "colour") & (b.variant == "desat") & b.ctrl_matched) | ((b.cue != "colour") & (b.variant == "blur") & b.gap.notna())]
    d["n_primary"] = (len(prim), "results/gaps/gaps.csv", "clip_b32 primary rows")
    d["n_primary_art"] = (int(prim.artwork_id.nunique()), "results/gaps/gaps.csv", "clip_b32 primary artworks")
    vc = qa.mask_on_named_object.value_counts()
    for k in ("YES", "PARTLY", "NO"):
        d[f"qa_red_{k}"] = (int(vc.get(k, 0)), "qa/qa_content_v2.csv", f"mask_on_named_object == {k}")
    a = pd.read_csv(R("data/processed/annotations_clean.csv"), usecols=["artwork_id"], low_memory=False)
    d["median_per_artwork"] = (float(a.groupby("artwork_id").size().median()), "data/processed/annotations_clean.csv", "median annotations per artwork (after cleaning)")
    d["gold_n"] = (len(pd.read_csv(R("data/annotation/gold_300.csv"))), "data/annotation/gold_300.csv", "rows")
    d["qa_any"] = (int(vc.get("YES", 0) + vc.get("PARTLY", 0)), "qa/qa_content_v2.csv", "mask_on_named_object in (YES, PARTLY)")
    d["qa_n"] = (len(qa), "qa/qa_content_v2.csv", "rows")
    d["qa_blue_yes"] = (int((qa.control_on_named_object == "YES").sum()), "qa/qa_content_v2.csv", "control_on_named_object == YES")
    k, n, z = int(vc.get("YES", 0) + vc.get("PARTLY", 0)), len(qa), 1.959963984540054
    c = (k + z * z / 2) / (n + z * z)
    h = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    d["qa_full_share"] = (vc.get("YES", 0) / n, "qa/qa_content_v2.csv", "YES / n")
    d["qa_partly_share"] = (k / n, "qa/qa_content_v2.csv", "(YES+PARTLY) / n")
    d["qa_wilson_lo"] = (c - h, "qa/qa_content_v2.csv", "Wilson 95% lower, YES+PARTLY")
    d["qa_wilson_hi"] = (c + h, "qa/qa_content_v2.csv", "Wilson 95% upper, YES+PARTLY")
    d["cs_artworks_both"] = (int(cs.query("encoder=='clip_b32' and variant=='desat' and comparison=='all_noncolour'").eval("n_artworks + n_artworks_excluded_unmatched_ctrl").iloc[0]),
                             "results/exploratory/colour_specificity.csv", "clip_b32/desat/all_noncolour n_artworks + n_artworks_excluded_unmatched_ctrl")
    return d


D = derived()

# share of citing annotations with an identical-g partner
CS0 = cs.query("encoder=='clip_b32' and variant=='desat' and comparison=='all_noncolour'").iloc[0]


def lookup(key):
    """key -> (value, source file, locator)."""
    p = key.split(".")
    h = p[0]
    if h == "pg":
        r = pg[(pg.encoder == p[1]) & (pg.cue == p[2])].iloc[0]
        return r[p[3]], "results/stats/primary_gaps.csv", f"encoder={p[1]}, cue={p[2]}, col={p[3]}"
    if h == "h2":
        r = h2[(h2.encoder == p[1]) & (h2.comparison == p[2].replace("-", " - "))].iloc[0]
        return r[p[3]], "results/stats/h2_differences.csv", f"encoder={p[1]}, comparison={p[2]}, col={p[3]}"
    if h == "sens":
        r = sens[(sens.analysis == p[1]) & (sens.encoder == p[2]) & (sens.cue == p[3])].iloc[0]
        return r[p[4]], "results/stats/sensitivity.csv", f"analysis={p[1]}, encoder={p[2]}, cue={p[3]}, col={p[4]}"
    if h == "mm":  # counts.json mixed_models
        mm = next(m for m in J["counts"]["mixed_models"] if m["encoder"] == p[1])
        v = mm[p[2]] if len(p) == 3 else mm[p[2]][int(p[3])]
        return v, "results/stats/counts.json", f"mixed_models[{p[1]}].{'.'.join(p[2:])}"
    if h == "mmt":  # mixed_model_<enc>.txt; term given with '_' for spaces is awkward, so use aliases
        term = {"lpips": "z_lpips_cited", "entropy": "emotion_entropy"}[p[2]]
        i = {"coef": 0, "lo": 1, "hi": 2, "p": 3}[p[3]]
        return MM[p[1]][term][i], f"results/stats/mixed_model_{p[1]}.txt", f"row {term}, col {p[3]}"
    if h == "cs":
        r = cs[(cs.encoder == p[1]) & (cs.variant == p[2]) & (cs.comparison == p[3])].iloc[0]
        return r[p[4]], "results/exploratory/colour_specificity.csv", f"encoder={p[1]}, variant={p[2]}, comparison={p[3]}, col={p[4]}"
    if h == "probe":
        r = probe[(probe.encoder == p[1]) & (probe.split == p[2])].iloc[0]
        return r[p[3]], "results/probe_metrics.csv", f"encoder={p[1]}, split={p[2]}, col={p[3]}"
    if h == "pe":
        r = pe[pe.encoder == p[1]].iloc[0]
        return r[p[2]], "results/probe_eval_extra.csv", f"encoder={p[1]}, col={p[2]}"
    if h == "kap":
        r = kap[(kap.subset == "main_all") & (kap.label == p[1])].iloc[0]
        return r[p[2]], "data/annotation/frozen/kappa_reported.csv", f"subset=main_all, label={p[1]}, col={p[2]}"
    if h == "llm":
        r = llm[llm.label == p[1]].iloc[0]
        return r[p[2]], "data/annotation/llm_vs_gold_heldout.csv", f"label={p[1]}, col={p[2]}"
    if h == "rob":
        r = rob[(rob.section == "llm_vs_gold") & (rob.label == p[1])].iloc[0]
        return r[p[2]], "data/annotation/robustness_independent_agreement.csv", f"section=llm_vs_gold, label={p[1]}, col={p[2]}"
    if h in J:
        v = J[h]
        for q in p[1:]:
            q = q.replace("~", "|")  # JSON keys such as 'clip_b32|colour' are written with '~' in placeholders
            v = v[int(q)] if isinstance(v, list) else v[q]
        return v, JFILE[h], ".".join(p[1:])
    if h == "d":
        v, f, loc = D[p[1]]
        return v, f, loc + " (recomputed read-only by manuscript/tools/build_manuscript.py)"
    if h == "cs0":
        return CS0[p[1]], "results/exploratory/colour_specificity.csv", f"clip_b32/desat/all_noncolour col={p[1]}"
    if h == "min" or h == "max":  # min/max over encoders or cues of a primary_gaps / sensitivity column
        src, rest = p[1], p[2:]
        if src == "pg":
            df = pg if rest[0] == "all" else pg[pg.cue == rest[0]]
            col = rest[1]
            loc = f"{h} of {col} over {'all rows' if rest[0] == 'all' else 'cue=' + rest[0]}"
            v = df[col].min() if h == "min" else df[col].max()
            return v, "results/stats/primary_gaps.csv", loc
        if src == "sens":
            df = sens[(sens.analysis == rest[0]) & (sens.cue == rest[1])]
            v = df[rest[2]].min() if h == "min" else df[rest[2]].max()
            return v, "results/stats/sensitivity.csv", f"{h} of {rest[2]} over encoders, analysis={rest[0]}, cue={rest[1]}"
        if src == "mmt":
            vals = [MM[e][{"lpips": "z_lpips_cited"}[rest[0]]][0] for e in MM]
            return (min(vals) if h == "min" else max(vals)), "results/stats/mixed_model_*.txt", f"{h} over encoders of z_lpips_cited coef"
        if src == "cs":
            df = cs[(cs.variant == rest[0]) & (cs.comparison == rest[1])]
            v = df[rest[2]].min() if h == "min" else df[rest[2]].max()
            return v, "results/exploratory/colour_specificity.csv", f"{h} over encoders of {rest[2]}, variant={rest[0]}, comparison={rest[1]}"
        if src == "train_val_gap":
            vals = [(probe[(probe.encoder == e) & (probe.split == "train")].accuracy.iloc[0]
                     - probe[(probe.encoder == e) & (probe.split == "val")].accuracy.iloc[0]) * 100 for e in MM]
            return (min(vals) if h == "min" else max(vals)), "results/probe_metrics.csv", f"{h} over encoders of (train - val accuracy) x 100"
        if src == "pe":
            df = pe[pe.encoder != "prior_baseline"]
            v = df[rest[0]].min() if h == "min" else df[rest[0]].max()
            return v, "results/probe_eval_extra.csv", f"{h} over encoders of {rest[0]}"
    raise KeyError(key)


MINUS = "\u2212"


def _hu(v, nd):
    """Round half up on the decimal representation of the stored value (0.5125 -> 0.513)."""
    from decimal import ROUND_HALF_UP, Decimal
    return float(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def fmt(v, f):
    v = float(v)
    if f[0] in "fsx" and f[1:].isdigit():
        v = _hu(v, int(f[1:]))
    elif f[0] == "p" and f[1:].isdigit():
        v = _hu(v * 100, int(f[1:])) / 100
    if f == "pv":  # p-value, two significant digits
        return f"{v:.2g}"
    if f == "i":
        s = f"{int(round(v)):,}"
    elif f.startswith("f"):
        s = f"{v:.{int(f[1:])}f}"
    elif f.startswith("s"):
        s = f"{v:+.{int(f[1:])}f}"
    elif f.startswith("p"):  # percent of a fraction
        s = f"{v * 100:.{int(f[1:])}f}"
    elif f.startswith("x"):  # plain number, n decimals (already in percent or points)
        s = f"{v:.{int(f[1:])}f}"
    elif f == "pv":  # p-value, two significant digits
        s = f"{v:.2g}"
    else:
        raise ValueError(f)
    return s.replace("-", MINUS)


def parse_written(s):
    return float(s.replace(MINUS, "-").replace(",", ""))


def matches(written, v, f):
    w = parse_written(written)
    v = float(v)
    if f == "i":
        return w == round(v)
    if f.startswith(("f", "s", "x")):
        nd = int(f[1:])
        return abs(w - _hu(v, nd)) < 1e-12 and fmt(v, f) == written
    if f == "pv":
        return fmt(v, f) == written
    if f.startswith("p"):
        return fmt(v, f) == written
    return False


rows = []
section = ["front matter"]
PH = re.compile(r"\{\{(.+?)\}\}")


def render(src):
    out = []
    for line in src.splitlines():
        hm = re.match(r"^(#{1,3})\s+(.*)", line)
        if hm:
            section[0] = PH.sub(lambda m: m.group(1).split("|")[0].replace("lit:", ""), hm.group(2))[:60]

        def sub(m):
            body = m.group(1)
            if body.startswith("lit:"):
                text, srcfile, loc, pat = body[4:].split("|")
                p = R(srcfile)
                txt = (MS / "tools" / "draft_extracted.txt").read_text() if srcfile == DRAFT else p.read_text(errors="replace")
                ok = re.search(pat, txt) is not None
                found = re.search(pat, txt).group(0) if ok else ""
                rows.append(dict(section=section[0], as_written=text, source_file=srcfile, locator=loc,
                                 source_value=found, match="yes" if ok else "NO"))
                return text
            key, f = body.split("|")
            v, srcfile, loc = lookup(key)
            w = fmt(v, f)
            rows.append(dict(section=section[0], as_written=w, source_file=srcfile, locator=loc,
                             source_value=repr(float(v)) if not isinstance(v, (int, np.integer)) else str(int(v)),
                             match="yes" if matches(w, v, f) else "NO"))
            return w
        out.append(PH.sub(sub, line))
    return "\n".join(out) + "\n"


src = (MS / "main.src.md").read_text()
md = render(src)

# ---------------------------------------------------------------- scan for digits outside placeholders
ALLOW = [r"ViT-B/32", r"ViT-L/14", r"so400m/14", r"Qwen3-8B", r"Qwen3", r"SAM 3", r"SigLIP 2", r"\bH[123]\b", r"\bS[1-6][abc]?\b",
         r"\bL\*", r"\bFigure \d\b", r"\bTable \d+\b", r"\bSection \d(\.\d)?\b", r"\bSections \d(\.\d)?[–-]\d(\.\d)?\b",
         r"^#{1,3} [\d.]+ ", r"\(\d\)", r"fig\d_[a-z_]+", r"\[@[^\]]+\]", r"figures/[\w./]+", r"\{#[\w:-]+\}",
         r"a\*", r"b\*", r"\bCIELAB\b", r"x_k", r"x_c", r"G_i", r"k = 1", r"\\sum_\{k=1\}\^\{K\}", r"\\frac\{1\}\{K\}",
         r"\bS\d[–-]S\d\b", r"\bH\d[–-]H\d\b", r"3/3", r"1/3", r"\b(?:first|second|third)\b",
         r"\bv1\.0\b", r"<[^>]*>", r"\(1 \\mid", r"\(1 \| ", r"95\s?%", r"\b9 x 512\b", r"L2-normalised", r"SHA-256", r"^---$", r"\bF1\b", r"^\d\. ", r"Share > 0"]
scan = PH.sub(" ", src)
for pat in ALLOW:
    scan = re.sub(pat, " ", scan, flags=re.M)
left = sorted(set(re.findall(r"[0-9][0-9.,]*", scan)))
for m in re.finditer(r"[0-9][0-9.,]*", scan):
    print("UNSOURCED:", repr(scan[max(0, m.start() - 50):m.end() + 20]))
unsourced = [x for x in left]

with open(MS / "numbers_audit.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["section", "as_written", "source_file", "locator", "source_value", "match"])
    w.writeheader()
    w.writerows(rows)
(MS / "main.md").write_text(md)
n_no = sum(r["match"] != "yes" for r in rows)
print(f"audit rows: {len(rows)}; mismatches: {n_no}; digits outside placeholders: {unsourced}")
sys.exit(1 if (n_no or unsourced) else 0)
