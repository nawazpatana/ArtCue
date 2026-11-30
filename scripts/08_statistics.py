"""
Week 2, step 8: statistics on the cue gaps (analysis plan, frozen before any gap results existed).

What it does
  Reads the per-annotation gaps from step 07 (gap = mean over region/colour controls of
  p(e|control) - p(e|cited edit), for the annotation's own emotion e) and reports:

  PRIMARY ANALYSIS
    - Main variants: colour = desat, content = blur, face = blur. Rows with ctrl_matched == True.
    - Per encoder x cue: n annotations, n artworks, mean gap with a 95% percentile CI from a
      cluster bootstrap over artworks (resample artworks with replacement, recompute the mean over
      all their annotations), median gap, share of gaps > 0, mean drop for the cited edit
      (p_orig - p_cited) and for the controls (p_orig - p_ctrl_mean).
    - H1: content and face mean gap > 0 (95% CI above 0).
    - H2: colour gap < content gap and colour gap < face gap. Per encoder, the differences
      colour - content and colour - face with cluster-bootstrap CIs; artworks are resampled jointly,
      so in each replicate all cues come from the same resampled artworks. H2 holds for an encoder
      when both CIs lie entirely below 0.
    - H3: H2 holds in k/3 encoders (reported per encoder and as a count).
    - Refutation rule (reported explicitly, per encoder): the result counts as refuted when the
      colour gap is >= the content gap with the CI of (colour - content) excluding 0 (lower bound
      > 0), or when no cue has a gap CI above 0.
    - Mixed-effects model per encoder, main variants, ctrl_matched rows (statsmodels MixedLM, REML):
        gap ~ C(cue, Treatment('content')) + emotion_entropy + z_lpips_cited + C(emotion),
        random intercept per artwork_id; z = standardised within encoder. If the fit does not
        converge, it is refitted with method='lbfgs' and the report says so.

  SENSITIVITY ANALYSES (same bootstrap summary; one row per analysis x encoder x cue)
    S1  second variants: colour = huerot, content/face = meanfill (ctrl_matched rows).
    S2  face-word subset: face cue, face_word == True (POST-HOC).
    S3  face masks inside the cited figure only: masks index (cue == 'face') joined on ann_id,
        mode == 'faces_in_cited_figure'.
    S4  strict region controls: content/face with ctrl_mode == 'matched' (drops 'relaxed_position').
    S5  colour controls separately: S5a gap_blur_only, S5b gap_noise_only (ctrl_matched rows);
        S5c colour gap including ctrl_matched == False rows.
    S6  annotations in only one of content/face: ann_ids that have rows for both the content and the
        face cue (anywhere in gaps.csv after the NaN drop, per encoder) are dropped.
    All sensitivity analyses use the main variants unless stated.

Inputs
  --gaps         results/gaps/gaps.csv (step 07)
  --masks-index  results/masks_index.csv (step 06; only for S3)
Outputs (in --out-dir, default results/stats/)
  primary_gaps.csv, h2_differences.csv, hypotheses.csv, mixed_model_<encoder>.txt, sensitivity.csv,
  counts.json (rows read, dropped and why), fig1_gaps_forest, fig2_gap_distributions,
  fig3_sensitivity (.png at 300 dpi and .pdf).

Example
  python scripts/08_statistics.py
  python scripts/08_statistics.py --gaps results/gaps_limit20/gaps.csv --masks-index results/masks_index_limit20.csv \\
      --out-dir results/stats_limit20 --bootstrap 2000

Bootstrap replicates are drawn from a generator seeded with (--seed, analysis, encoder, cue), so
results are identical across runs and do not depend on the order of the analyses.
"""
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd

from artcue import common as cm  # not 'C': patsy's C() in the model formula must not resolve to this module
from artcue import paths

MAIN = {"colour": "desat", "content": "blur", "face": "blur"}
SECOND = {"colour": "huerot", "content": "meanfill", "face": "meanfill"}
CUES = ["colour", "content", "face"]
CHUNK = 500  # bootstrap replicates per vectorised block

# colour-blind-safe (Okabe-Ito) colours with distinct grey levels, plus distinct marker shapes and fills
ENC_STYLE = [dict(color="#000000", marker="o", mfc="#000000"),
             dict(color="#D55E00", marker="s", mfc="white"),
             dict(color="#56B4E9", marker="^", mfc="#56B4E9")]

SENS_LABELS = {
    "primary": "Primary",
    "S1_second_variants": "S1 second variants",
    "S2_face_word_posthoc": "S2 face-word subset (post hoc)",
    "S3_faces_in_cited_figure": "S3 faces in cited figure",
    "S4_strict_region_controls": "S4 strict region controls",
    "S5a_colour_blur_control_only": "S5a colour, blur control only",
    "S5b_colour_noise_control_only": "S5b colour, noise control only",
    "S5c_colour_incl_unmatched": "S5c colour incl. unmatched controls",
    "S6_content_or_face_only": "S6 in only one of content/face",
}


def to_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes"])


def rng_for(seed, *key):
    return np.random.default_rng(cm.stable_seed(seed, *key))


def cluster_bootstrap(df: pd.DataFrame, col: str, B: int, rng) -> np.ndarray:
    """Means of `col` over all annotations of artworks resampled with replacement (B replicates)."""
    agg = df.groupby("artwork_id")[col].agg(["sum", "count"])
    S, N = agg["sum"].to_numpy(float), agg["count"].to_numpy(float)
    n, out = len(S), np.empty(B)
    for b0 in range(0, B, CHUNK):
        b1 = min(B, b0 + CHUNK)
        idx = rng.integers(0, n, size=(b1 - b0, n))
        out[b0:b1] = S[idx].sum(1) / N[idx].sum(1)
    return out


def summarise(df: pd.DataFrame, col: str, B: int, rng) -> dict:
    d = df[df[col].notna()]
    if len(d) == 0:
        return dict(n_annotations=0, n_artworks=0)
    boots = cluster_bootstrap(d, col, B, rng)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(n_annotations=int(len(d)), n_artworks=int(d.artwork_id.nunique()),
                mean_gap=float(d[col].mean()), ci_low=float(lo), ci_high=float(hi),
                median_gap=float(d[col].median()), share_gap_pos=float((d[col] > 0).mean()),
                mean_drop_cited=float((d.p_orig - d.p_cited).mean()),
                mean_drop_ctrl=float((d.p_orig - d.p_ctrl_mean).mean()))


def main_rows(G: pd.DataFrame, variants=MAIN) -> pd.DataFrame:
    keep = np.zeros(len(G), bool)
    for cue, v in variants.items():
        keep |= ((G.cue == cue) & (G.variant == v)).to_numpy()
    return G[keep]


def joint_differences(P: pd.DataFrame, B: int, rng) -> dict:
    """colour - content and colour - face, artworks resampled jointly across cues."""
    arts = np.array(sorted(P.artwork_id.unique()))
    pos = {a: i for i, a in enumerate(arts)}
    S, N = np.zeros((len(arts), 3)), np.zeros((len(arts), 3))
    for j, cue in enumerate(CUES):
        agg = P[P.cue == cue].groupby("artwork_id").gap.agg(["sum", "count"])
        ii = [pos[a] for a in agg.index]
        S[ii, j], N[ii, j] = agg["sum"].to_numpy(), agg["count"].to_numpy()
    point = S.sum(0) / N.sum(0)
    n, means = len(arts), np.empty((B, 3))
    for b0 in range(0, B, CHUNK):
        b1 = min(B, b0 + CHUNK)
        idx = rng.integers(0, n, size=(b1 - b0, n))
        with np.errstate(invalid="ignore", divide="ignore"):
            means[b0:b1] = S[idx].sum(1) / N[idx].sum(1)
    out = {}
    for j, cue in ((1, "content"), (2, "face")):
        d = means[:, 0] - means[:, j]
        ok = np.isfinite(d)
        lo, hi = np.percentile(d[ok], [2.5, 97.5]) if ok.any() else (np.nan, np.nan)
        out[cue] = dict(diff=float(point[0] - point[j]), ci_low=float(lo), ci_high=float(hi),
                        n_valid_replicates=int(ok.sum()))
    return out


def fit_mixed(P: pd.DataFrame, enc: str, path: str) -> dict:
    import statsmodels.formula.api as smf
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    d = P.dropna(subset=["gap", "emotion_entropy", "lpips_cited", "emotion", "cue"]).copy()
    sd = d.lpips_cited.std()
    d["z_lpips_cited"] = (d.lpips_cited - d.lpips_cited.mean()) / (sd if sd > 0 else 1.0)
    formula = "gap ~ C(cue, Treatment('content')) + emotion_entropy + z_lpips_cited + C(emotion)"
    # Convergence = statsmodels' own `converged` flag. Warnings are recorded either way; statsmodels often
    # warns "MLE may be on the boundary" even when the random-effect variance is clearly > 0, so a warning
    # alone does not trigger the refit. A variance estimate that really is ~0 is flagged separately.
    notes, res, method = [], None, "failed"
    for kw in ({}, {"method": "lbfgs"}):
        name = kw.get("method", "default (bfgs)")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                r = smf.mixedlm(formula, d, groups=d["artwork_id"]).fit(reml=True, **kw)
                err = None
            except Exception as e:  # noqa: BLE001 - reported in the output file
                r, err = None, f"{type(e).__name__}: {e}"
        conv_w = [str(x.message) for x in w if issubclass(x.category, ConvergenceWarning)]
        other_w = [str(x.message) for x in w if not issubclass(x.category, ConvergenceWarning)]
        ok = r is not None and bool(getattr(r, "converged", False))
        notes.append(dict(method=name, converged=ok, error=err,
                          convergence_warnings=sorted(set(conv_w)), other_warnings=sorted(set(other_w))[:10]))
        if r is not None and (res is None or ok):
            res = r
        if ok:
            method = name
            break
    var_re = float(res.cov_re.iloc[0, 0]) if res is not None else float("nan")
    boundary = bool(res is not None and var_re <= 1e-6 * float(res.scale))
    with open(path, "w") as f:
        f.write(f"Mixed-effects model, encoder = {enc}\n{formula}\nrandom intercept: artwork_id; REML\n")
        f.write(f"z_lpips_cited standardised within encoder: mean {d.lpips_cited.mean():.5f}, sd {sd:.5f}\n")
        f.write(f"n rows = {len(d)}, n artworks = {d.artwork_id.nunique()}\n")
        f.write("reference levels: cue = content; emotion = first level alphabetically present "
                f"({sorted(d.emotion.unique())[0]})\n\n")
        for nt in notes:
            f.write(f"fit attempt: method={nt['method']} converged={nt['converged']}\n")
            if nt["error"]:
                f.write(f"  error: {nt['error']}\n")
            for m in nt["convergence_warnings"]:
                f.write(f"  ConvergenceWarning: {m}\n")
            for m in nt["other_warnings"]:
                f.write(f"  warning: {m}\n")
        if len(notes) > 1:
            why = "failed with an error" if notes[0]["error"] else "did not converge"
            f.write(f"NOTE: the default fit {why}; refitted with method='lbfgs'.\n")
        if not notes[-1]["converged"]:
            f.write("NOTE: no fit converged; coefficients below (if any) are NOT reliable.\n")
        if res is not None:
            f.write(f"artwork random-intercept variance {var_re:.6g}, residual variance {float(res.scale):.6g}"
                    + (" -> ON THE BOUNDARY (~0): the model is effectively OLS\n" if boundary else "\n"))
        if res is not None:
            ci = res.conf_int()
            tab = pd.DataFrame({"coef": res.params, "ci_low": ci[0], "ci_high": ci[1], "p_value": res.pvalues})
            f.write("\n" + tab.to_string(float_format=lambda x: f"{x:.6g}") + "\n\n")
            f.write(str(res.summary()) + "\n")
    out = dict(encoder=enc, n=int(len(d)), n_artworks=int(d.artwork_id.nunique()),
               converged=bool(notes[-1]["converged"]), method=method, refit_lbfgs=len(notes) > 1,
               var_artwork=var_re, re_variance_on_boundary=boundary,
               convergence_warnings=sorted({m for nt in notes for m in nt["convergence_warnings"]}))
    if res is not None:
        ci = res.conf_int()
        for term in ("C(cue, Treatment('content'))[T.colour]", "C(cue, Treatment('content'))[T.face]"):
            if term in res.params:
                k = term.split("[T.")[1].rstrip("]")
                out[f"coef_{k}_vs_content"] = float(res.params[term])
                out[f"ci_{k}_vs_content"] = [float(ci.loc[term, 0]), float(ci.loc[term, 1])]
                out[f"p_{k}_vs_content"] = float(res.pvalues[term])
    return out


# ---------------------------------------------------------------- figures
def _save(fig, out_dir, name):
    fig.savefig(os.path.join(out_dir, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, name + ".pdf"), bbox_inches="tight")


def _forest(ax, rows, encoders, ylabels):
    """rows: list of DataFrames (one per y position) with columns encoder, mean_gap, ci_low, ci_high."""
    k = len(encoders)
    off = np.linspace(-0.25, 0.25, k) if k > 1 else [0.0]
    for e_i, enc in enumerate(encoders):
        st = ENC_STYLE[e_i % len(ENC_STYLE)]
        ys, xs, lo, hi = [], [], [], []
        for y, r in enumerate(rows):
            r = r[r.encoder == enc]
            if len(r) and pd.notna(r.mean_gap.iloc[0]):
                ys.append(y + off[e_i]); xs.append(r.mean_gap.iloc[0])
                lo.append(r.mean_gap.iloc[0] - r.ci_low.iloc[0]); hi.append(r.ci_high.iloc[0] - r.mean_gap.iloc[0])
        ax.errorbar(xs, ys, xerr=[lo, hi], fmt=st["marker"], color=st["color"], mfc=st["mfc"],
                    mec=st["color"], ms=5, capsize=2, lw=1, label=enc)
    ax.axvline(0, color="0.4", lw=0.8, ls="--")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(ylabels)
    ax.invert_yaxis()
    ax.set_xlabel("Gap: mean p(e | controls) - p(e | cited edit)")
    ax.legend(frameon=False, fontsize=8, loc="best")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def figures(prim, sens, P_all, encoders, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})

    fig, ax = plt.subplots(figsize=(5, 2.6))
    _forest(ax, [prim[prim.cue == c] for c in CUES], encoders,
            [f"{c} ({MAIN[c]})" for c in CUES])
    _save(fig, out_dir, "fig1_gaps_forest"); plt.close(fig)

    fig, axes = plt.subplots(1, len(encoders), figsize=(3.2 * len(encoders), 3), sharey=True, squeeze=False)
    for ax, enc in zip(axes[0], encoders):
        data = [P_all[(P_all.encoder == enc) & (P_all.cue == c)].gap.dropna().to_numpy() for c in CUES]
        pos = [i for i, x in enumerate(data) if len(x) > 1]
        if pos:
            vp = ax.violinplot([data[i] for i in pos], positions=pos, showmedians=True, showextrema=False, widths=0.8)
            for b in vp["bodies"]:
                b.set_facecolor("0.75"); b.set_edgecolor("0.2"); b.set_alpha(1)
            vp["cmedians"].set_color("black")
        for i, x in enumerate(data):
            if len(x):
                ax.plot(i, x.mean(), "D", color="black", mfc="white", ms=4)
        ax.axhline(0, color="0.4", lw=0.8, ls="--")
        ax.set_xticks(range(len(CUES))); ax.set_xticklabels(CUES)
        ax.set_xlabel(enc)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0][0].set_ylabel("Annotation gap (main variants)")
    _save(fig, out_dir, "fig2_gap_distributions"); plt.close(fig)

    both = pd.concat([prim.assign(analysis="primary"), sens], ignore_index=True)
    keys = [(a, c) for a in SENS_LABELS for c in CUES if ((both.analysis == a) & (both.cue == c)).any()]
    rows = [both[(both.analysis == a) & (both.cue == c)] for a, c in keys]
    fig, ax = plt.subplots(figsize=(6, 0.32 * len(keys) + 0.8))
    _forest(ax, rows, encoders, [f"{SENS_LABELS[a]}: {c}" for a, c in keys])
    _save(fig, out_dir, "fig3_sensitivity"); plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaps", default=os.path.join(paths.GAPS_DIR, "gaps.csv"))
    ap.add_argument("--masks-index", default=os.path.join(paths.RESULTS, "masks_index.csv"))
    ap.add_argument("--out-dir", default=paths.STATS_DIR)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=cm.SEED)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    cm.set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    B = args.bootstrap

    G = pd.read_csv(args.gaps)
    for c in ("ctrl_matched", "face_word"):
        G[c] = to_bool(G[c])
    counts = {"gaps_file": args.gaps, "rows_read": int(len(G)), "bootstrap": B, "seed": args.seed}
    nan = G[G.gap.isna()]
    counts["dropped_nan_gap"] = {"total": int(len(nan)),
                                 "by_encoder_cue_variant": {f"{e}|{c}|{v}": int(n) for (e, c, v), n in
                                                            nan.groupby(["encoder", "cue", "variant"]).size().items()}}
    G = G[G.gap.notna()].copy()
    encoders = [e for e in cm.ENCODERS if e in set(G.encoder)] + sorted(set(G.encoder) - set(cm.ENCODERS))

    M = main_rows(G)
    counts["main_variant_rows"] = int(len(M))
    counts["excluded_ctrl_matched_false_main"] = {f"{e}|{c}": int(n) for (e, c), n in
                                                  M[~M.ctrl_matched].groupby(["encoder", "cue"]).size().items()}
    P_all = M[M.ctrl_matched]
    counts["primary_rows"] = int(len(P_all))

    # ---- primary
    prim_rows, h2_rows, hyp_rows, mixed = [], [], [], []
    for enc in encoders:
        P = P_all[P_all.encoder == enc]
        for cue in CUES:
            s = summarise(P[P.cue == cue], "gap", B, rng_for(args.seed, "primary", enc, cue))
            prim_rows.append(dict(encoder=enc, cue=cue, variant=MAIN[cue], **s))
        jd = joint_differences(P, B, rng_for(args.seed, "h2_joint", enc)) if set(CUES) <= set(P.cue) else {}
        for cue, r in jd.items():
            h2_rows.append(dict(encoder=enc, comparison=f"colour - {cue}", **r))
        mixed.append(fit_mixed(P, enc, os.path.join(args.out_dir, f"mixed_model_{enc}.txt")))
    prim = pd.DataFrame(prim_rows)
    h2 = pd.DataFrame(h2_rows)

    for enc in encoders:
        pr = prim[prim.encoder == enc].set_index("cue")
        above = {c: bool(pr.at[c, "ci_low"] > 0) if c in pr.index and pd.notna(pr.at[c, "ci_low"]) else False
                 for c in CUES}
        hh = h2[h2.encoder == enc].set_index("comparison") if len(h2) else pd.DataFrame()
        below = {c: bool(hh.at[f"colour - {c}", "ci_high"] < 0) if f"colour - {c}" in hh.index else False
                 for c in ("content", "face")}
        refute_a = bool(hh.at["colour - content", "ci_low"] > 0) if "colour - content" in hh.index else False
        refute_b = not any(above.values())
        hyp_rows.append(dict(encoder=enc, H1_content=above["content"], H1_face=above["face"],
                             H1=above["content"] and above["face"],
                             H2_vs_content=below["content"], H2_vs_face=below["face"],
                             H2=below["content"] and below["face"],
                             refuted_colour_ge_content=refute_a, refuted_no_cue_above_0=refute_b,
                             refuted=refute_a or refute_b))
    hyp = pd.DataFrame(hyp_rows)
    k = int(hyp.H2.sum()) if len(hyp) else 0
    h3 = f"H2 holds in {k}/{len(hyp)} encoders"

    # ---- sensitivity
    sens_rows = []

    def add(analysis, df, cues, col="gap", variants=MAIN, note=""):
        for enc in encoders:
            d = df[df.encoder == enc]
            for cue in cues:
                s = summarise(d[d.cue == cue], col, B, rng_for(args.seed, analysis, enc, cue))
                sens_rows.append(dict(analysis=analysis, encoder=enc, cue=cue, variant=variants[cue],
                                      gap_column=col, note=note, **s))

    S1 = main_rows(G, SECOND)
    add("S1_second_variants", S1[S1.ctrl_matched], CUES, variants=SECOND)
    add("S2_face_word_posthoc", P_all[P_all.face_word], ["face"], note="post hoc")
    if os.path.exists(args.masks_index):
        mi = pd.read_csv(args.masks_index)
        inside = set(mi[(mi.cue == "face") & (mi["mode"] == "faces_in_cited_figure")].ann_id)
        add("S3_faces_in_cited_figure", P_all[P_all.ann_id.isin(inside)], ["face"])
        counts["S3_masks_index"] = args.masks_index
    else:
        counts["S3_masks_index"] = f"MISSING ({args.masks_index}); S3 not run"
    add("S4_strict_region_controls", P_all[P_all.ctrl_mode == "matched"], ["content", "face"])
    add("S5a_colour_blur_control_only", P_all, ["colour"], col="gap_blur_only")
    add("S5b_colour_noise_control_only", P_all, ["colour"], col="gap_noise_only")
    add("S5c_colour_incl_unmatched", M, ["colour"], note="includes ctrl_matched == False")
    both_ids = {}
    for enc in encoders:
        g = G[G.encoder == enc]
        both_ids[enc] = set(g[g.cue == "content"].ann_id) & set(g[g.cue == "face"].ann_id)
    only = P_all[[a not in both_ids[e] for e, a in zip(P_all.encoder, P_all.ann_id)]]
    add("S6_content_or_face_only", only, ["content", "face"])
    counts["S6_ann_ids_in_both_content_and_face"] = {e: len(v) for e, v in both_ids.items()}
    sens = pd.DataFrame(sens_rows)

    # ---- write
    prim.to_csv(os.path.join(args.out_dir, "primary_gaps.csv"), index=False)
    h2.to_csv(os.path.join(args.out_dir, "h2_differences.csv"), index=False)
    hyp.to_csv(os.path.join(args.out_dir, "hypotheses.csv"), index=False)
    sens.to_csv(os.path.join(args.out_dir, "sensitivity.csv"), index=False)
    counts["mixed_models"] = mixed
    counts["H3"] = h3
    cm.write_json(os.path.join(args.out_dir, "counts.json"), counts)
    if not args.no_figures:
        figures(prim, sens, P_all, encoders, args.out_dir)

    # ---- plain-language summary
    pd.set_option("display.width", 200)
    print(prim.round(4).to_string(index=False))
    print()
    print(h2.round(4).to_string(index=False))
    print(f"\nRows read {counts['rows_read']}, dropped for NaN gap {counts['dropped_nan_gap']['total']}, "
          f"primary rows {counts['primary_rows']}. Bootstrap {B} replicates, seed {args.seed}.")
    for r in hyp_rows:
        pr = prim[prim.encoder == r["encoder"]].set_index("cue")
        txt = ", ".join(f"{c} {pr.at[c, 'mean_gap']:+.4f} [{pr.at[c, 'ci_low']:+.4f}, {pr.at[c, 'ci_high']:+.4f}]"
                        for c in CUES if c in pr.index)
        print(f"\n{r['encoder']}: {txt}")
        print(f"  H1 (content and face gaps above 0): {'supported' if r['H1'] else 'not supported'}"
              f" (content {'yes' if r['H1_content'] else 'no'}, face {'yes' if r['H1_face'] else 'no'})")
        print(f"  H2 (colour gap below content and face): {'holds' if r['H2'] else 'does not hold'}"
              f" (vs content {'yes' if r['H2_vs_content'] else 'no'}, vs face {'yes' if r['H2_vs_face'] else 'no'})")
        print(f"  Refutation rule: {'MET' if r['refuted'] else 'not met'}"
              + (" (colour >= content, CI excludes 0)" if r["refuted_colour_ge_content"] else "")
              + (" (no cue gap CI above 0)" if r["refuted_no_cue_above_0"] else ""))
    print(f"\nH3: {h3}.")
    for m in mixed:
        print(f"Mixed model {m['encoder']}: n={m['n']}, converged={m['converged']} ({m['method']})"
              + (", refitted with lbfgs" if m["refit_lbfgs"] else "")
              + (", artwork variance ON BOUNDARY" if m["re_variance_on_boundary"] else "")
              + (f"; warnings: {'; '.join(m['convergence_warnings'])}" if m["convergence_warnings"] else ""))


if __name__ == "__main__":
    main()
