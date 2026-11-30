"""
Week 2, step 7: cue-targeted edits, matched controls and cue-reliance gaps.

What it does
  For each test annotation in a cue group, removes the cue the viewer cited and, as a
  control, a comparable cue they did not cite, then measures how much each probe's
  probability for the viewer's emotion e falls:

      Gap_i = [p(e|x) - p(e|x_c)] - mean_k [p(e|x) - p(e|x_k)]  =  mean_k p(e|x_k) - p(e|x_c)

  A positive gap means the model relies on the cited cue more than on the control.

  Cue groups (from the frozen LLM tags in data/processed/test_cues_llm.csv):
    colour  llm_COLOUR_LIGHT == 1, artwork not near black-and-white
            cited:   desat  (luminance-preserving desaturation)  | huerot (180 deg hue rotation)
            control: global Gaussian blur and additive noise, each LPIPS-matched to the cited
                     edit (sharpness and grain are not colour/light). Gap uses their mean.
    content llm_CONTENT == 1 with a usable SAM 3 mask (results/masks_index.csv, status ok)
    face    llm_FACE_BODY == 1 with a usable face mask
            cited:   blur (strong Gaussian blur in the mask) | meanfill (mask -> image mean colour)
            control: the same mask shape moved to N_REGION_CONTROLS uncited places matched in
                     area and distance from centre (IECLA-style), same edit, mean over controls.
                     If no shape shift fits, k area-matched blob regions outside the cited (face:
                     all-face) region instead (ctrl_mode area_matched_blobs; excluded in S4).
  Flags carried for the analysis: face_word (explanation contains a word from
  config/face_words.txt), emotion_entropy, edit size (LPIPS of cited edit and mean control).

Inputs
  data/processed/test_cues_llm.csv, data/processed/artworks.csv, results/masks_index.csv + results/masks/, results/probes/<enc>.pt,
  config/face_words.txt
Outputs
  results/gaps/parts/<artwork>.csv          per-artwork rows (resume: existing parts are skipped)
  results/gaps/gaps.csv                     one row per encoder x annotation x cue x variant
  results/gaps/gap_summary.csv              n, mean, median gap per encoder x cue x variant
                                        (+ face-word subset); no CIs here (that is step 8).
                                        ctrl_matched = False marks colour controls whose LPIPS is
                                        more than 20% off the cited edit, or regions with too few
                                        controls; report how many and exclude them in step 8.
  results/contact_sheets/<run>/         original | cited edit | one control, captioned

Example
  python scripts/07_score_edits.py --limit-artworks 20 --contact 15          # smoke test
  python scripts/07_score_edits.py --contact 100                             # full run
"""
import argparse
import os
import textwrap
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from artcue import common as C
from artcue import paths

# npz key prefix of the SAM 3 "face" instance masks; must match pkey() in 06_find_masks.py
FACE_PREFIX = "p_" + format(C.stable_seed("prompt", "face"), "08x") + "#"


def all_faces(z, hw) -> np.ndarray:
    """Union of every 'face' instance mask stored for the artwork (not the '#union' key)."""
    out = np.zeros(hw, bool)
    for k in z.files:
        if k.startswith(FACE_PREFIX) and not k.endswith("#union"):
            out |= z[k].astype(bool)
    return out


class Lpips:
    def __init__(self, device):
        import lpips, torch
        self.m = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self.device, self.torch = device, torch

    def __call__(self, a: np.ndarray, bs: list[np.ndarray]) -> np.ndarray:
        t = self.torch
        to = lambda x: t.tensor(x, dtype=t.float32, device=self.device).permute(2, 0, 1)[None] / 127.5 - 1
        out = []
        with t.no_grad():
            A = to(a)
            for i in range(0, len(bs), 32):
                B = t.cat([to(b) for b in bs[i:i + 32]])
                out.append(self.m(A.expand(len(B), -1, -1, -1), B).flatten().cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


def match_lpips(lp, orig, make, target, lo, hi, iters=12):
    """Binary search a monotone edit strength so LPIPS(orig, make(s)) ~ target."""
    best = None
    for _ in range(iters):
        mid = (lo + hi) / 2
        img = make(mid)
        d = float(lp(orig, [img])[0])
        if best is None or abs(d - target) < abs(best[1] - target):
            best = (img, d, mid)
        if d < target:
            lo = mid
        else:
            hi = mid
    return best  # (image, lpips, strength)


def contact_sheet(path, panels, caption):
    h = 256
    ims = []
    for p in panels:
        im = Image.fromarray(p)
        ims.append(im.resize((round(im.width * h / im.height), h)))
    W = sum(i.width for i in ims) + 10 * (len(ims) + 1)
    lines = textwrap.wrap(caption, 110)[:6]
    sheet = Image.new("RGB", (W, h + 20 + 14 * len(lines)), "white")
    x = 10
    for im in ims:
        sheet.paste(im, (x, 10)); x += im.width + 10
    d = ImageDraw.Draw(sheet)
    for j, ln in enumerate(lines):
        d.text((10, h + 14 + 14 * j), ln, fill="black")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sheet.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=list(C.ENCODERS))
    ap.add_argument("--limit-artworks", type=int, default=None)
    ap.add_argument("--probe-suffix", default="", help="e.g. _limit300 to use smoke-test probes")
    ap.add_argument("--contact", type=int, default=0, help="contact sheets per cue x variant")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    C.set_seed()

    cues = pd.read_csv(paths.TEST_CUES)
    cues["ann_id"] = np.arange(len(cues))
    art = pd.read_csv(paths.ARTWORKS).set_index("artwork_id")
    suffix = f"_limit{args.limit_artworks}" if args.limit_artworks else ""
    midx = pd.read_csv(os.path.join(paths.RESULTS, f"masks_index{suffix}.csv"))
    mdir = paths.MASKS_DIR + suffix
    words = C.load_face_words()
    cues["face_word"] = cues["utterance"].map(lambda t: C.has_face_word(t, words))
    cues["near_bw_art"] = cues["artwork_id"].map(art["near_bw"])

    groups = []
    col = cues[(cues.llm_COLOUR_LIGHT == 1) & (~cues.near_bw_art)]
    groups.append(col.assign(cue="colour", mask_key="", prompts="", area_frac=np.nan))
    ok = midx[midx.status == "ok"][["ann_id", "cue", "mask_key", "prompts", "area_frac"]]
    groups.append(cues.merge(ok, on="ann_id"))
    G = pd.concat(groups, ignore_index=True)
    if args.limit_artworks:
        rng = np.random.default_rng(C.SEED)
        keep_ids = rng.choice(sorted(cues.artwork_id.unique()), args.limit_artworks, replace=False)
        G = G[G.artwork_id.isin(keep_ids)]
    print("annotations per cue group:", G.cue.value_counts().to_dict(),
          "| face-word subset of face group:", int(G[(G.cue == "face") & G.face_word].shape[0]))

    # contact-sheet picks (fixed in advance), keyed by (ann_id, cue) so an annotation picked for
    # one cue does not also produce sheets for its other cues
    picks = set()
    if args.contact:
        for cue, g in G.groupby("cue"):
            picks |= {(a, cue) for a in g.sample(min(args.contact, len(g)), random_state=C.SEED).ann_id}

    encs = {n: C.load_encoder(n, args.device) for n in args.encoders}
    probes = {n: C.load_probe(n + args.probe_suffix)[:2] for n in args.encoders}
    lp = Lpips(args.device)
    gdir = os.path.join(paths.GAPS_DIR + suffix, "parts")
    os.makedirs(gdir, exist_ok=True)
    run = "full" if not args.limit_artworks else "smoke"

    ids = sorted(G.artwork_id.unique())
    t0 = time.time()
    for n, aid in enumerate(ids):
        part = os.path.join(gdir, C.safe_name(aid) + ".csv")
        if os.path.exists(part):
            continue
        sub = G[G.artwork_id == aid]
        orig = C.load_work_image(art.loc[aid, "image_path"])
        imgs = {"orig": orig}
        meta = {}  # key -> dict(lpips, controls=[keys], ctrl_mode)

        if (sub.cue == "colour").any():
            for v, fn in C.COLOUR_EDITS.items():
                k = f"colour|{v}"
                imgs[k] = fn(orig)
                d = float(lp(orig, [imgs[k]])[0])
                cb = match_lpips(lp, orig, lambda r: C.global_blur(orig, r), d, 0.0, 80.0)
                cn = match_lpips(lp, orig, lambda s: C.add_noise(orig, s, C.stable_seed(aid, v)), d, 0.0, 0.6)
                imgs[k + "|ctrl_blur"], imgs[k + "|ctrl_noise"] = cb[0], cn[0]
                meta[k] = dict(lpips=d, controls=[k + "|ctrl_blur", k + "|ctrl_noise"], lpips_ctrl=(cb[1] + cn[1]) / 2,
                               ctrl_matched=bool(abs(cb[1] - d) <= 0.2 * d and abs(cn[1] - d) <= 0.2 * d),
                               ctrl_mode=f"blur_r={cb[2]:.2f}(lpips {cb[1]:.3f});noise_s={cn[2]:.3f}(lpips {cn[1]:.3f})")

        region_keys = sub.loc[sub.cue != "colour", "mask_key"].unique()
        if len(region_keys):
            z = np.load(os.path.join(mdir, C.safe_name(aid) + ".npz"))
            for mk in region_keys:
                mask = z[mk]
                # face controls avoid ALL faces in the artwork; content controls avoid only the cited mask
                avoid = mask | all_faces(z, mask.shape) if mk.startswith("cited_face_") else mask
                ctrls, mode = C.sample_control_masks(mask, avoid, C.N_REGION_CONTROLS, C.stable_seed(aid, mk))
                for v, fn in C.REGION_EDITS.items():
                    k = f"{mk}|{v}"
                    imgs[k] = fn(orig, mask)
                    ck = [f"{k}|ctrl{j}" for j in range(len(ctrls))]
                    for kk, cm in zip(ck, ctrls):
                        imgs[kk] = fn(orig, cm)
                    d = lp(orig, [imgs[k]] + [imgs[kk] for kk in ck])
                    meta[k] = dict(lpips=float(d[0]), controls=ck, ctrl_mode=mode, ctrl_matched=mode != "insufficient",
                                   lpips_ctrl=float(d[1:].mean()) if len(ck) else np.nan)

        keys = list(imgs)
        probs = {}
        for name, enc in encs.items():
            F = C.encode_arrays(enc, [imgs[k] for k in keys], batch=args.batch)
            P = C.probe_probs(F, *probes[name])
            probs[name] = dict(zip(keys, P))

        rows = []
        for _, r in sub.iterrows():
            e = C.EMO_INDEX[r.emotion]
            variants = C.COLOUR_EDITS if r.cue == "colour" else C.REGION_EDITS
            for v in variants:
                k = f"colour|{v}" if r.cue == "colour" else f"{r.mask_key}|{v}"
                m = meta[k]
                for name in encs:
                    pr = probs[name]
                    p0, pc = pr["orig"][e], pr[k][e]
                    pk = np.array([pr[c][e] for c in m["controls"]])
                    gap = float(pk.mean() - pc) if len(pk) else np.nan
                    row = dict(encoder=name, ann_id=r.ann_id, artwork_id=aid, emotion=r.emotion, cue=r.cue,
                               variant=v, mask_key=r.mask_key, p_orig=p0, p_cited=pc,
                               p_ctrl_mean=float(pk.mean()) if len(pk) else np.nan, n_ctrl=len(pk),
                               ctrl_mode=m["ctrl_mode"], ctrl_matched=m["ctrl_matched"], gap=gap, lpips_cited=m["lpips"],
                               lpips_ctrl_mean=m.get("lpips_ctrl", np.nan), area_frac=r.area_frac,
                               face_word=bool(r.face_word), emotion_entropy=r.emotion_entropy,
                               pred_orig=C.EMOTIONS[int(pr["orig"].argmax())])
                    if r.cue == "colour":
                        row["gap_blur_only"] = float(pk[0] - pc)
                        row["gap_noise_only"] = float(pk[1] - pc)
                    rows.append(row)
                if (r.ann_id, r.cue) in picks:
                    first = m["controls"][0] if m["controls"] else k
                    g0 = [x["gap"] for x in rows if x["ann_id"] == r.ann_id and x["variant"] == v]
                    cap = (f"{r.cue}/{v} | emotion={r.emotion} | NP={r.prompts if isinstance(r.prompts, str) and r.prompts else '-'} "
                           f"| gaps {', '.join(f'{x:+.3f}' for x in g0)} ({', '.join(encs)}) | {r.utterance}")
                    contact_sheet(os.path.join(paths.CONTACT_DIR, run, r.cue, f"{v}_{r.ann_id}.png"),
                                  [orig, imgs[k], imgs[first]], cap)
        pd.DataFrame(rows).to_csv(part, index=False)
        if n % 25 == 0:
            el = time.time() - t0
            print(f"{n + 1}/{len(ids)} artworks, {el:.0f}s, ~{el / (n + 1) * (len(ids) - n - 1) / 60:.0f} min left", flush=True)

    parts = [os.path.join(gdir, f) for f in sorted(os.listdir(gdir)) if f.endswith(".csv")]
    gaps = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    gaps.to_csv(os.path.join(paths.GAPS_DIR + suffix, "gaps.csv"), index=False)
    summ = []
    for subset, df in (("all", gaps), ("face_word", gaps[(gaps.cue == "face") & gaps.face_word])):
        s = (df.groupby(["encoder", "cue", "variant"])
             .agg(n=("gap", "count"), mean_gap=("gap", "mean"), median_gap=("gap", "median"),
                  share_ctrl_matched=("ctrl_matched", "mean")).reset_index().assign(subset=subset))
        summ.append(s)
    summ = pd.concat(summ).round(4)
    summ.to_csv(os.path.join(paths.GAPS_DIR + suffix, "gap_summary.csv"), index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
