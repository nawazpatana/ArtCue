"""
Step 9 (EXPLORATORY, POST HOC): colour specificity of the colour gap.

Defined on 2 Dec 2026, AFTER the frozen results (08) were seen. Not part of the frozen analysis plan;
every output is labelled exploratory / post hoc.

Question
  On the same artworks, does desaturation lower p(viewer's emotion) more, relative to the
  LPIPS-matched blur/noise controls, for annotations that cite colour (llm_COLOUR_LIGHT = 1)
  than for annotations that do not?

Interpretation caveat (verified before this script was written)
  In 07 the colour edits and their controls are made once per ARTWORK (noise seed
  stable_seed(artwork_id, variant)) and the probes see only the image. So the gap of an annotation
  depends only on (artwork, emotion): annotations with the same emotion on the same artwork have
  identical gaps (4,860 such cells in gaps.csv, spread 0.0). The citing vs non-citing contrast
  therefore measures whether the emotions chosen by colour-citing viewers are more colour-sensitive
  for the model, not anything about the act of citing colour itself.

Sample
  Test annotations with in_cue_analysis on artworks that are not near black-and-white, restricted
  to artworks with >= 1 colour-citing AND >= 1 non-citing annotation. Main analysis uses artworks
  whose colour controls are LPIPS-matched (ctrl_matched, same rule as 07; as in 08's primary).

Per artwork (exactly as 07; Lpips and match_lpips are imported from scripts/07_score_edits.py)
  x = original; x_c = desat | huerot; x_k = global blur and additive noise, each LPIPS-matched to x_c.
  For every annotation with emotion e and each probe:
      drop_cited = p(e|x) - p(e|x_c),  drop_ctrl = p(e|x) - mean_k p(e|x_k)
      g = drop_cited - drop_ctrl = mean_k p(e|x_k) - p(e|x_c)        (07's gap)
  07 encodes each artwork's colour AND content/face images in one fp16 batch, and the batch contents
  change the encoder output by up to ~1e-3; so the region images are rebuilt in 07's order and encoded
  with the colour images (only colour probabilities are kept).
  Gate: before the full run, 20 colour annotations (seeded) are recomputed and p_orig, p_cited,
  p_ctrl_mean and gap must match results/gaps/gaps.csv within 1e-6 for every encoder and variant.

Comparisons (per encoder x variant x comparison set)
  mean g (citing) - mean g (non-citing), 95% artwork-cluster bootstrap CI (artworks resampled
  jointly for both groups, B = 10,000, as 08), and a mixed model
  g ~ cites_colour + C(emotion) + (1 | artwork), REML.
  Variants: desat (main), huerot (robustness).
  Comparison sets: all non-citing (main); non-citing that cite CONTENT or FACE_BODY (robustness).
  Each set is restricted to artworks that still have both groups.

Outputs (results/exploratory/)
  parts/<artwork>.csv                         per-artwork probabilities (resume: existing parts skipped)
  colour_specificity_annotations.csv          one row per encoder x variant x annotation
  colour_specificity.csv                      the comparison table
  colour_specificity_mixed.txt                mixed-model fits
  colour_specificity_summary.txt              short text summary
  colour_specificity_forest.png / .pdf        forest plot of the differences
  verify_vs_gaps.csv                          the 20-annotation reproduction check
  CHECKSUMS_exploratory.txt                   sha256 of the outputs above (not parts/)

Run
  python scripts/09_colour_specificity.py              # verify, compute, analyse
  python scripts/09_colour_specificity.py --stage analyse
"""
import argparse
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

from artcue import common as cm  # not 'C': patsy's C() in the model formula must not resolve to this module
from artcue import paths

OUT = os.path.join(paths.RESULTS, "exploratory")
PARTS = os.path.join(OUT, "parts")
ROLES = ["cited", "ctrl_blur", "ctrl_noise"]
TOL = 1e-6
LABEL = "EXPLORATORY, POST HOC (defined after the frozen results)"
ENC_STYLE = [dict(color="#000000", marker="o", mfc="#000000"),  # as 08
             dict(color="#D55E00", marker="s", mfc="white"),
             dict(color="#56B4E9", marker="^", mfc="#56B4E9")]


def load_07():
    spec = importlib.util.spec_from_file_location("s07", os.path.join(paths.ROOT, "scripts", "07_score_edits.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sample(cues, art):
    c = cues[cues.in_cue_analysis.astype(bool) & ~cues.artwork_id.map(art.near_bw).astype(bool)].copy()
    c["cites_colour"] = c.llm_COLOUR_LIGHT == 1
    c["other_cue"] = (c.llm_CONTENT == 1) | (c.llm_FACE_BODY == 1)
    a = c.groupby("artwork_id").cites_colour.agg(["sum", "count"])
    both = a[(a["sum"] >= 1) & (a["sum"] < a["count"])].index
    return c[c.artwork_id.isin(both)]


# ---------------------------------------------------------------- compute (GPU)
def region_keys_07(cues):
    """artwork_id -> mask keys in 07's order (07 encodes them in the same fp16 batch as the colour images,
    and batch composition changes the encoder output by up to ~1e-3, so they are rebuilt here too)."""
    midx = pd.read_csv(os.path.join(paths.RESULTS, "masks_index.csv"))
    ok = midx[midx.status == "ok"][["ann_id", "cue", "mask_key", "prompts", "area_frac"]]
    R = cues.merge(ok, on="ann_id")
    return {a: list(g.mask_key.unique()) for a, g in R.groupby("artwork_id", sort=False)}


def compute_artwork(aid, art, encs, probes, lp, m07, batch, region_keys):
    """Same images, in the same order, as 07 for this artwork; returns one row per encoder x colour image
    with all class probabilities (region images are encoded only to keep 07's batches, not stored)."""
    orig = cm.load_work_image(art.loc[aid, "image_path"])
    imgs, meta = {"orig": orig}, {}
    for v, fn in cm.COLOUR_EDITS.items():
        k = f"colour|{v}"
        imgs[k] = fn(orig)
        d = float(lp(orig, [imgs[k]])[0])
        cb = m07.match_lpips(lp, orig, lambda r: cm.global_blur(orig, r), d, 0.0, 80.0)
        cn = m07.match_lpips(lp, orig, lambda s: cm.add_noise(orig, s, cm.stable_seed(aid, v)), d, 0.0, 0.6)
        imgs[k + "|ctrl_blur"], imgs[k + "|ctrl_noise"] = cb[0], cn[0]
        meta[v] = dict(lpips_cited=d, lpips_ctrl_mean=(cb[1] + cn[1]) / 2,
                       ctrl_matched=bool(abs(cb[1] - d) <= 0.2 * d and abs(cn[1] - d) <= 0.2 * d))
    colour_keys = list(imgs)
    if region_keys:  # as 07: same masks, controls, seeds and key order (LPIPS of region edits not needed)
        z = np.load(os.path.join(paths.MASKS_DIR, cm.safe_name(aid) + ".npz"))
        for mk in region_keys:
            mask = z[mk]
            avoid = mask | m07.all_faces(z, mask.shape) if mk.startswith("cited_face_") else mask
            ctrls, _ = cm.sample_control_masks(mask, avoid, cm.N_REGION_CONTROLS, cm.stable_seed(aid, mk))
            for v, fn in cm.REGION_EDITS.items():
                imgs[f"{mk}|{v}"] = fn(orig, mask)
                for j, cmask in enumerate(ctrls):
                    imgs[f"{mk}|{v}|ctrl{j}"] = fn(orig, cmask)
    keys = list(imgs)
    rows = []
    for name, enc in encs.items():
        P = cm.probe_probs(cm.encode_arrays(enc, [imgs[k] for k in keys], batch=batch), *probes[name])
        for k, p in zip(keys[:len(colour_keys)], P[:len(colour_keys)]):
            v = k.split("|")[1] if "|" in k else ""
            role = "orig" if k == "orig" else ("cited" if k.count("|") == 1 else k.split("|")[2])
            rows.append(dict(artwork_id=aid, encoder=name, variant=v, role=role,
                             **{f"p_{e}": float(x) for e, x in zip(cm.EMOTIONS, p)},
                             **(meta[v] if v else {})))
    return pd.DataFrame(rows)


def compute(arts, art, args, m07, rkeys):
    os.makedirs(PARTS, exist_ok=True)
    todo = [a for a in arts if not os.path.exists(os.path.join(PARTS, cm.safe_name(a) + ".csv"))]
    if not todo:
        return
    encs = {n: cm.load_encoder(n, args.device) for n in args.encoders}
    probes = {n: cm.load_probe(n)[:2] for n in args.encoders}  # saved full-run probes; nothing is retrained
    lp = m07.Lpips(args.device)
    t0 = time.time()
    for i, aid in enumerate(todo):
        df = compute_artwork(aid, art, encs, probes, lp, m07, args.batch, rkeys.get(aid, []))
        tmp = os.path.join(PARTS, ".tmp.csv")
        df.to_csv(tmp, index=False)
        os.replace(tmp, os.path.join(PARTS, cm.safe_name(aid) + ".csv"))
        if (i + 1) % 50 == 0 or i + 1 == len(todo):
            el = time.time() - t0
            print(f"{i + 1}/{len(todo)} artworks, {el:.0f}s, ~{el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min left", flush=True)


def annotation_table(S, arts):
    P = pd.concat([pd.read_csv(os.path.join(PARTS, cm.safe_name(a) + ".csv")) for a in arts], ignore_index=True)
    rows = []
    for (enc, aid), g in P.groupby(["encoder", "artwork_id"]):
        po = g[g.role == "orig"].iloc[0]
        for v in cm.COLOUR_EDITS:
            gv = g[g.variant == v].set_index("role")
            for r in S[S.artwork_id == aid].itertuples():
                col = f"p_{r.emotion}"
                p_orig, p_cited = po[col], gv.loc["cited", col]
                p_ctrl = (gv.loc["ctrl_blur", col] + gv.loc["ctrl_noise", col]) / 2
                rows.append(dict(encoder=enc, variant=v, ann_id=r.ann_id, artwork_id=aid, emotion=r.emotion,
                                 cites_colour=r.cites_colour, other_cue=r.other_cue,
                                 p_orig=p_orig, p_cited=p_cited, p_ctrl_mean=p_ctrl,
                                 drop_cited=p_orig - p_cited, drop_ctrl_blur=p_orig - gv.loc["ctrl_blur", col],
                                 drop_ctrl_noise=p_orig - gv.loc["ctrl_noise", col], drop_ctrl_mean=p_orig - p_ctrl,
                                 gap=p_ctrl - p_cited, lpips_cited=gv.loc["cited", "lpips_cited"],
                                 lpips_ctrl_mean=gv.loc["cited", "lpips_ctrl_mean"],
                                 ctrl_matched=bool(gv.loc["cited", "ctrl_matched"])))
    return pd.DataFrame(rows)


def verify(S, art, args, m07, rkeys):
    rng = np.random.default_rng(cm.stable_seed(cm.SEED, "09_verify"))
    pick = rng.choice(sorted(S[S.cites_colour].ann_id), 20, replace=False)
    arts = sorted(S[S.ann_id.isin(pick)].artwork_id.unique())
    compute(arts, art, args, m07, rkeys)
    A = annotation_table(S[S.ann_id.isin(pick)], arts)
    G = pd.read_csv(os.path.join(paths.GAPS_DIR, "gaps.csv"),
                    usecols=["encoder", "ann_id", "cue", "variant", "p_orig", "p_cited", "p_ctrl_mean", "gap", "ctrl_matched"])
    G = G[(G.cue == "colour") & G.ann_id.isin(pick)]
    M = A.merge(G, on=["encoder", "ann_id", "variant"], suffixes=("", "_07"))
    cols = ["p_orig", "p_cited", "p_ctrl_mean", "gap"]
    M["max_abs_diff"] = np.max([np.abs(M[c] - M[c + "_07"]) for c in cols], axis=0)
    M["ctrl_matched_same"] = M.ctrl_matched == M.ctrl_matched_07.astype(str).str.lower().isin(["true", "1"])
    M[["encoder", "variant", "ann_id", "max_abs_diff", "ctrl_matched_same"]].to_csv(os.path.join(OUT, "verify_vs_gaps.csv"), index=False)
    n_exp = 20 * len(args.encoders) * len(cm.COLOUR_EDITS)
    mx = float(M.max_abs_diff.max())
    print(f"verify: {len(M)}/{n_exp} rows matched to gaps.csv; max |diff| {mx:.2e} (tol {TOL:g}); "
          f"ctrl_matched equal {int(M.ctrl_matched_same.sum())}/{len(M)}")
    if len(M) != n_exp or mx > TOL or not M.ctrl_matched_same.all():
        sys.exit("VERIFY FAILED: recomputed colour edits do not reproduce gaps.csv; stopping before the full run.")


# ---------------------------------------------------------------- analysis
def both_groups(d):
    a = d.groupby("artwork_id").cites_colour.agg(["sum", "count"])
    keep = a[(a["sum"] >= 1) & (a["sum"] < a["count"])].index
    return d[d.artwork_id.isin(keep)]


def boot_diff(d, B, rng):
    arts = np.array(sorted(d.artwork_id.unique()))
    pos = pd.Series(np.arange(len(arts)), index=arts)
    S, N = np.zeros((len(arts), 2)), np.zeros((len(arts), 2))
    for j, flag in enumerate((True, False)):
        agg = d[d.cites_colour == flag].groupby("artwork_id").gap.agg(["sum", "count"])
        S[pos[agg.index], j], N[pos[agg.index], j] = agg["sum"], agg["count"]
    n, out = len(arts), np.empty(B)
    for b0 in range(0, B, 500):
        b1 = min(B, b0 + 500)
        idx = rng.integers(0, n, size=(b1 - b0, n))
        m = S[idx].sum(1) / N[idx].sum(1)
        out[b0:b1] = m[:, 0] - m[:, 1]
    return np.percentile(out, [2.5, 97.5])


def mixed(d):
    import statsmodels.formula.api as smf
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    d = d.assign(cites=d.cites_colour.astype(int))
    formula = "gap ~ cites + C(emotion)"
    res, notes = None, []
    for kw in ({}, {"method": "lbfgs"}):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                r = smf.mixedlm(formula, d, groups=d["artwork_id"]).fit(reml=True, **kw)
            except Exception as e:  # noqa: BLE001 - reported
                r = None; notes.append(f"{kw or 'default'}: error {type(e).__name__}: {e}")
        cw = sorted({str(x.message) for x in w if issubclass(x.category, ConvergenceWarning)})
        ok = r is not None and bool(r.converged)
        notes.append(f"fit {kw.get('method', 'default (bfgs)')}: converged={ok}" + (f"; warnings: {cw}" if cw else ""))
        if r is not None and (res is None or ok):
            res = r
        if ok:
            break
    if res is None:
        return dict(converged=False), notes, None
    ci = res.conf_int()
    return (dict(converged=bool(res.converged), coef=float(res.params["cites"]), ci_low=float(ci.loc["cites", 0]),
                 ci_high=float(ci.loc["cites", 1]), p_value=float(res.pvalues["cites"]),
                 var_artwork=float(res.cov_re.iloc[0, 0]), var_resid=float(res.scale)), notes, res)


def analyse(S, args):
    arts = sorted(S.artwork_id.unique())
    missing = [a for a in arts if not os.path.exists(os.path.join(PARTS, cm.safe_name(a) + ".csv"))]
    if missing:
        sys.exit(f"{len(missing)} artworks not computed yet; run without --stage analyse first.")
    A = annotation_table(S, arts)
    A.to_csv(os.path.join(OUT, "colour_specificity_annotations.csv"), index=False)
    rows, mix_txt = [], [f"{LABEL}\nMixed models: gap ~ cites + C(emotion), random intercept artwork_id, REML\n"]
    sets = {"all_noncolour": lambda d: d, "noncolour_cites_content_or_face": lambda d: d[d.cites_colour | d.other_cue]}
    for enc in args.encoders:
        for v in cm.COLOUR_EDITS:
            for sname, f in sets.items():
                d0 = A[(A.encoder == enc) & (A.variant == v)]
                n_unmatched = int(d0[~d0.ctrl_matched].artwork_id.nunique())
                d = both_groups(f(d0[d0.ctrl_matched]))
                ci = boot_diff(d, args.bootstrap, np.random.default_rng(cm.stable_seed(cm.SEED, "09", enc, v, sname)))
                mc, mn = d[d.cites_colour].gap.mean(), d[~d.cites_colour].gap.mean()
                # identical-g check: citing annotations with a same-artwork, same-emotion non-citing partner
                ne = d[~d.cites_colour][["artwork_id", "emotion"]].drop_duplicates()
                partner = d[d.cites_colour].merge(ne, on=["artwork_id", "emotion"])
                mm, notes, res = mixed(d)
                rows.append(dict(analysis=LABEL.split(" (")[0], encoder=enc, variant=v, comparison=sname,
                                 n_artworks=d.artwork_id.nunique(),
                                 n_ann_citing=int(d.cites_colour.sum()), n_ann_noncolour=int((~d.cites_colour).sum()),
                                 n_artworks_excluded_unmatched_ctrl=n_unmatched,
                                 mean_gap_citing=mc, mean_gap_noncolour=mn, diff=mc - mn, ci_low=ci[0], ci_high=ci[1],
                                 mean_drop_cited_citing=d[d.cites_colour].drop_cited.mean(),
                                 mean_drop_cited_noncolour=d[~d.cites_colour].drop_cited.mean(),
                                 mm_coef_cites=mm.get("coef"), mm_ci_low=mm.get("ci_low"), mm_ci_high=mm.get("ci_high"),
                                 mm_p=mm.get("p_value"), mm_converged=mm.get("converged"),
                                 n_citing_with_same_emotion_noncolour_partner=len(partner)))
                mix_txt.append(f"\n=== {enc} | {v} | {sname} | n={len(d)}, artworks={d.artwork_id.nunique()}\n"
                               + "\n".join(notes) + "\n" + (res.summary().as_text() if res is not None else "no fit") + "\n")
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "colour_specificity.csv"), index=False)
    with open(os.path.join(OUT, "colour_specificity_mixed.txt"), "w") as fh:
        fh.write("".join(mix_txt))
    forest(T, args.encoders)
    summary(T, args)
    write_checksums()
    return T


def forest(T, encoders):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = [("desat", "all_noncolour"), ("desat", "noncolour_cites_content_or_face"),
             ("huerot", "all_noncolour"), ("huerot", "noncolour_cites_content_or_face")]
    labels = ["Desaturation, all non-colour", "Desaturation, non-colour citing content/face",
              "Hue rotation, all non-colour", "Hue rotation, non-colour citing content/face"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    off = np.linspace(-0.22, 0.22, len(encoders))
    for i, enc in enumerate(encoders):
        st = ENC_STYLE[i % 3]
        r = [T[(T.encoder == enc) & (T.variant == v) & (T.comparison == s)].iloc[0] for v, s in order]
        x = np.array([q["diff"] for q in r])
        ax.errorbar(x, np.arange(len(r)) + off[i], xerr=[x - [q.ci_low for q in r], [q.ci_high for q in r] - x],
                    fmt=st["marker"], color=st["color"], mfc=st["mfc"], mec=st["color"], ms=5, capsize=2, lw=1, label=enc)
    ax.axvline(0, color="0.4", lw=0.8, ls="--")
    ax.set_yticks(range(len(order))); ax.set_yticklabels(labels, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("Mean colour gap, colour-citing minus non-colour annotations\n(same artworks; 95% artwork-cluster bootstrap CI)", fontsize=8)
    ax.set_title("Exploratory, post hoc: colour specificity", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"colour_specificity_forest.{ext}"), dpi=300, bbox_inches="tight")


def summary(T, args):
    m = T[T.comparison == "all_noncolour"]
    L = [f"{LABEL}: colour specificity of the colour gap (scripts/09_colour_specificity.py)", "",
         "Question: on the same artworks, is the colour gap (07's definition: mean p(e|LPIPS-matched blur/noise) - "
         "p(e|colour edit)) larger for annotations that cite colour than for annotations that do not?", "",
         "Caveat: the edited images are the same for every annotation on an artwork and the probes see only the image, "
         "so g depends only on (artwork, emotion). The contrast measures whether the emotions chosen by colour-citing "
         "viewers are more colour-sensitive for the model, not anything about the act of citing colour.", "",
         f"Sample: artworks with >= 1 colour-citing and >= 1 non-colour annotation, controls LPIPS-matched; "
         f"bootstrap B = {args.bootstrap} over artworks.", ""]
    for r in T.itertuples():
        L.append(f"{r.encoder:9s} {r.variant:6s} {r.comparison:32s} artworks {r.n_artworks:5d}  citing {r.n_ann_citing:5d}  "
                 f"non-colour {r.n_ann_noncolour:5d}  diff {r.diff:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]  "
                 f"mixed coef {r.mm_coef_cites:+.4f} [{r.mm_ci_low:+.4f}, {r.mm_ci_high:+.4f}] p={r.mm_p:.3g}"
                 + ("" if r.mm_converged else " (NOT converged)"))
    L += ["", f"Citing annotations with a non-colour annotation of the same emotion on the same artwork (identical g): "
          + ", ".join(f"{r.encoder}/{r.variant}: {r.n_citing_with_same_emotion_noncolour_partner}/{r.n_ann_citing}" for r in m.itertuples())]
    with open(os.path.join(OUT, "colour_specificity_summary.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")


def write_checksums():
    files = sorted(f for f in os.listdir(OUT) if os.path.isfile(os.path.join(OUT, f)) and f != "CHECKSUMS_exploratory.txt")
    with open(os.path.join(OUT, "CHECKSUMS_exploratory.txt"), "w") as fh:
        for f in files:
            fh.write(f"{cm.sha256_file(os.path.join(OUT, f))}  {f}\n")
        nparts = len([p for p in os.listdir(PARTS) if p.endswith(".csv")])
        fh.write(f"# parts/: {nparts} per-artwork files (not listed)\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "verify", "analyse"], default="all")
    ap.add_argument("--encoders", nargs="+", default=list(cm.ENCODERS))
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    cm.set_seed()
    os.makedirs(OUT, exist_ok=True)
    cues = pd.read_csv(paths.TEST_CUES)
    cues["ann_id"] = np.arange(len(cues))
    art = pd.read_csv(paths.ARTWORKS).set_index("artwork_id")
    S = sample(cues, art)
    print(f"{LABEL}\nsample: {S.artwork_id.nunique()} artworks, {len(S)} annotations "
          f"({int(S.cites_colour.sum())} colour-citing)")
    if args.stage in ("all", "verify"):
        m07 = load_07()
        rkeys = region_keys_07(cues)
        verify(S, art, args, m07, rkeys)
        if args.stage == "verify":
            return
        compute(sorted(S.artwork_id.unique()), art, args, m07, rkeys)
    T = analyse(S, args)
    print(T[["encoder", "variant", "comparison", "n_artworks", "n_ann_citing", "n_ann_noncolour",
             "diff", "ci_low", "ci_high", "mm_coef_cites", "mm_p"]].to_string(index=False))


if __name__ == "__main__":
    main()
