"""QA views for content and face masks/controls (read-only: no change to masks, gaps or analysis).

Rows: the 20 content and 20 face rows of qa/qa_sheets.csv (n 21-60), plus 30 more content rows
(n 61-90) drawn with np.random.default_rng(20261202) from all content rows with a gap (main variant
blur), excluding the 20 already in qa_sheets.csv.

Each view (512 px high panels): 1 original + cited mask in a red contour; 2 original + first
control region in a blue contour (controls rebuilt with common.sample_control_masks and 07's seed,
checked against gaps.csv); 3 the blurred cited edit. Noun phrase above, explanation below.
No gap values are drawn or printed.

Outputs: qa/views/<n>_<cue>.png, qa/qa_content_v2.csv (content rows only: n, ann_id, noun_phrase,
view_path and three empty judgment columns). The CSV is not overwritten once any judgment is filled in.
Run: .venv-gpu/bin/python qa/make_qa_views.py [--views-dir DIR] [--only N ...] [--no-csv]

History: first written and run 1 Dec 2026 22:31 UTC (copy in _archive/qa_snapshots_2026-12-02/), when it
wrote qa/qa_content_face_v2.csv. Restored 2 Dec 2026 with three changes: qa_sheets.csv rows are de-duplicated
on (n, cue, sheet_path) rather than whole rows (row 23 is entered twice with different verdict text); the
CSV output is qa/qa_content_v2.csv; and --views-dir/--only/--no-csv allow re-rendering elsewhere to check
the existing views without overwriting them. Row selection, controls and drawing are unchanged.
"""
import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, binary_erosion

from artcue import common as C, paths

ROOT = paths.ROOT
QA = os.path.join(ROOT, "qa")
VIEWS = os.path.join(QA, "views")
H = 512
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
RED, BLUE = (255, 0, 0), (0, 90, 255)


def pkey(p):  # same as 06_find_masks.pkey
    return "p_" + format(C.stable_seed("prompt", p), "08x")


FACE_PREFIX = pkey("face") + "#"


def all_faces(z, hw):  # same as 07_score_edits.all_faces
    out = np.zeros(hw, bool)
    for k in z.files:
        if k.startswith(FACE_PREFIX) and not k.endswith("#union"):
            out |= z[k].astype(bool)
    return out


def resize(arr, h=H, nearest=False):
    im = Image.fromarray(arr if arr.dtype == np.uint8 else arr.astype(np.uint8) * 255)
    w = round(im.width * h / im.height)
    im = im.resize((w, h), Image.NEAREST if nearest else Image.BICUBIC)
    return np.asarray(im) if not nearest else np.asarray(im) > 127


def outlined(img, mask, colour, width=3):
    """img (already 512 high) with the mask boundary drawn `width` px thick."""
    out = img.copy()
    if mask is None or not mask.any():
        return out
    edge = mask & ~binary_erosion(mask, iterations=1, border_value=0)
    edge = binary_dilation(edge, iterations=width - 1) if width > 1 else edge
    out[edge] = colour
    return out


def wrap(draw, text, font, max_w):
    words, lines, cur = str(text).split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=font) <= max_w:
            cur = t
        else:
            lines.append(cur); cur = w
    if cur:
        lines.append(cur)
    return lines


def view(path, panels, labels, noun_phrase, header_small, explanation):
    gap = 12
    W = sum(p.shape[1] for p in panels) + gap * (len(panels) + 1)
    big, small, lab = ImageFont.truetype(FONT_B, 34), ImageFont.truetype(FONT, 18), ImageFont.truetype(FONT, 16)
    tmp = ImageDraw.Draw(Image.new("RGB", (W, 10)))
    np_lines = wrap(tmp, f"NP: {noun_phrase}", big, W - 2 * gap)
    ex_lines = wrap(tmp, explanation, small, W - 2 * gap)[:8]
    top = gap + 42 * len(np_lines) + 26 + 22
    Ht = top + H + 10 + 24 * len(ex_lines) + gap
    sheet = Image.new("RGB", (W, Ht), "white")
    d = ImageDraw.Draw(sheet)
    y = gap
    for ln in np_lines:
        d.text((gap, y), ln, font=big, fill="black"); y += 42
    d.text((gap, y), header_small, font=small, fill=(90, 90, 90)); y += 26
    x = gap
    for p, (t, c) in zip(panels, labels):
        d.text((x, y), t, font=lab, fill=c)
        sheet.paste(Image.fromarray(p), (x, top)); x += p.shape[1] + gap
    y = top + H + 10
    for ln in ex_lines:
        d.text((gap, y), ln, font=small, fill="black"); y += 24
    sheet.save(path)


JUDGE = ["mask_on_named_object", "control_on_named_object", "note"]
OUT_CSV = os.path.join(QA, "qa_content_v2.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views-dir", default=VIEWS, help="where to write the PNGs (default qa/views)")
    ap.add_argument("--only", type=int, nargs="*", help="render only these n (CSV is then not written)")
    ap.add_argument("--no-csv", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.views_dir, exist_ok=True)
    write_csv = not args.no_csv and not args.only
    if write_csv and os.path.exists(OUT_CSV):
        old = pd.read_csv(OUT_CSV, keep_default_na=False, dtype=str)
        if (old[JUDGE] != "").any().any():
            raise SystemExit(f"{OUT_CSV} already has judgments filled in; not overwriting. Use --no-csv.")
    cues = pd.read_csv(paths.TEST_CUES); cues["ann_id"] = np.arange(len(cues))
    cues = cues.set_index("ann_id")
    art = pd.read_csv(paths.ARTWORKS).set_index("artwork_id")
    g = pd.read_csv(os.path.join(paths.GAPS_DIR, "gaps.csv"),
                    usecols=["encoder", "ann_id", "artwork_id", "cue", "variant", "mask_key", "n_ctrl",
                             "ctrl_mode", "gap", "lpips_cited", "lpips_ctrl_mean"])
    g = g[(g.encoder == "clip_b32") & (g.variant == "blur") & (g.cue.isin(["content", "face"]))]
    g["has_gap"] = g.gap.notna()
    g = g.drop(columns="gap").set_index(["ann_id", "cue"])

    qa = pd.read_csv(os.path.join(QA, "qa_sheets.csv"), keep_default_na=False, dtype=str)
    qa = qa.drop_duplicates(subset=["n", "cue", "sheet_path"])
    qa = qa[qa.cue.isin(["content", "face"])]
    rows = [(int(r.n), r.cue, int(os.path.basename(r.sheet_path)[:-4].split("_")[1]), r.sheet_path)
            for r in qa.itertuples()]
    used = {a for _, c, a, _ in rows if c == "content"}
    pool = sorted(a for (a, c), r in g.iterrows() if c == "content" and r.has_gap and a not in used)
    extra = np.random.default_rng(20261202).choice(pool, 30, replace=False)
    rows += [(61 + i, "content", int(a), "") for i, a in enumerate(extra)]

    lp = None
    out, checks = [], []
    assert len(rows) == 70 and len({n for n, *_ in rows}) == 70, "expected 70 distinct rows (n 21-90)"
    for n, cue, aid_ann, sheet in rows:
        name = f"{n:02d}_{cue}.png"
        if cue == "content":
            out.append(dict(n=n, ann_id=aid_ann, noun_phrase=cues.loc[aid_ann].llm_noun_phrase,
                            view_path=os.path.join("qa", "views", name), **{k: "" for k in JUDGE}))
        if args.only and n not in args.only:
            continue
        r = g.loc[(aid_ann, cue)]
        c = cues.loc[aid_ann]
        aid, mk = r.artwork_id, r.mask_key
        z = np.load(os.path.join(paths.MASKS_DIR, C.safe_name(aid) + ".npz"))
        orig = C.load_work_image(art.loc[aid, "image_path"])
        mask = z[mk].astype(bool)
        avoid = mask | all_faces(z, mask.shape) if mk.startswith("cited_face_") else mask
        ctrls, mode = C.sample_control_masks(mask, avoid, C.N_REGION_CONTROLS, C.stable_seed(aid, mk))
        edit = C.region_blur(orig, mask)
        # check the rebuilt controls against what 07 used
        ok_mode = (mode == r.ctrl_mode) and (len(ctrls) == int(r.n_ctrl))
        lp_diff = np.nan
        if ctrls:
            if lp is None:
                import importlib.util
                spec = importlib.util.spec_from_file_location("s07", os.path.join(ROOT, "scripts", "07_score_edits.py"))
                m07 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m07)
                lp = m07.Lpips("cuda")
            d = lp(orig, [edit] + [C.region_blur(orig, cm) for cm in ctrls])
            lp_diff = max(abs(float(d[0]) - r.lpips_cited), abs(float(d[1:].mean()) - r.lpips_ctrl_mean))
        checks.append((n, ok_mode, lp_diff))

        o512 = resize(orig)
        p1 = outlined(o512, resize(mask, nearest=True), RED)
        p2 = outlined(o512, resize(ctrls[0], nearest=True), BLUE) if ctrls else o512
        p3 = resize(edit)
        np_text = c.llm_noun_phrase if isinstance(c.llm_noun_phrase, str) and c.llm_noun_phrase.strip() else "(none)"
        view(os.path.join(args.views_dir, name), [p1, p2, p3],
             [("1  cited mask (red)", RED), ("2  first control region (blue)" if ctrls else "2  no control region", BLUE),
              ("3  blurred cited region", (0, 0, 0))],
             np_text, f"#{n}  {cue}  ann {aid_ann}  emotion: {c.emotion}", c.utterance)
    if write_csv:
        pd.DataFrame(out).to_csv(OUT_CSV, index=False)
    ch = pd.DataFrame(checks, columns=["n", "ctrl_mode_and_count_match", "max_lpips_diff"])
    print(f"{len(ch)} views to {args.views_dir}; csv {'written' if write_csv else 'not written'}; "
          f"controls match 07 (mode and count): {int(ch.ctrl_mode_and_count_match.sum())}/{len(ch)}; "
          f"max LPIPS difference vs gaps.csv: {np.nanmax(ch.max_lpips_diff):.2e}")
    if not ch.ctrl_mode_and_count_match.all():
        print(ch[~ch.ctrl_mode_and_count_match].to_string(index=False))


if __name__ == "__main__":
    main()
