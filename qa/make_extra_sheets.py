"""Blur panels for the content QA rows that have no contact sheet (read-only: no change to masks, gaps or analysis).

The full run (07) made contact sheets for only 20 content annotations; qa/qa_content_v2.csv also has 30 extra
rows (n 61-90). For every row this script renders the same three panels 07 draws, original | blurred cited
region | blurred first control, using 07's own contact_sheet() with an empty caption, cropped to the panel
area (top 270 px), so no caption or gap value is drawn. Controls are rebuilt with common.sample_control_masks
and 07's seed, as in qa/make_qa_views.py (all 70 match gaps.csv).

Check: for the 20 rows that do have a 07 contact sheet, the rendered panels are compared pixel for pixel with
the top 270 px of that sheet. Only rows without a sheet are written.

Output: qa/sheets_extra/<n>_content.png
Run: .venv-gpu/bin/python qa/make_extra_sheets.py
"""
import importlib.util
import os

import numpy as np
import pandas as pd
from PIL import Image

from artcue import common as C, paths

ROOT = paths.ROOT
QA = os.path.join(ROOT, "qa")
OUT = os.path.join(QA, "sheets_extra")
CROP = 270  # 07: panels at y 10..266, caption text from y 270


def panels_image(m07, tmp, orig, mask, aid, mk):
    ctrls, _ = C.sample_control_masks(mask, mask, C.N_REGION_CONTROLS, C.stable_seed(aid, mk))
    edit = C.region_blur(orig, mask)
    first = C.region_blur(orig, ctrls[0]) if ctrls else edit  # 07: first control, else the cited edit
    m07.contact_sheet(tmp, [orig, edit, first], "")
    im = Image.open(tmp).convert("RGB")
    return im.crop((0, 0, im.width, CROP))


def main():
    spec = importlib.util.spec_from_file_location("s07", os.path.join(ROOT, "scripts", "07_score_edits.py"))
    m07 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m07)
    os.makedirs(OUT, exist_ok=True)
    art = pd.read_csv(paths.ARTWORKS).set_index("artwork_id")
    g = pd.read_csv(os.path.join(paths.GAPS_DIR, "gaps.csv"), usecols=["encoder", "ann_id", "artwork_id", "cue", "variant", "mask_key"])
    g = g[(g.encoder == "clip_b32") & (g.variant == "blur") & (g.cue == "content")].set_index("ann_id")
    qa = pd.read_csv(os.path.join(QA, "qa_content_v2.csv"), keep_default_na=False, dtype=str)
    tmp = os.path.join(OUT, ".tmp.png")
    checked, written = [], 0
    for n, a in zip(qa.n.astype(int), qa.ann_id.astype(int)):
        r = g.loc[a]
        aid, mk = r.artwork_id, r.mask_key
        assert not mk.startswith("cited_face_")  # content masks only; face masks would also avoid all faces
        z = np.load(os.path.join(paths.MASKS_DIR, C.safe_name(aid) + ".npz"))
        orig = C.load_work_image(art.loc[aid, "image_path"])
        im = panels_image(m07, tmp, orig, z[mk].astype(bool), aid, mk)
        sheet = os.path.join(paths.CONTACT_DIR, "full", "content", f"blur_{a}.png")
        if os.path.exists(sheet):
            ref = Image.open(sheet).convert("RGB")
            ref = ref.crop((0, 0, ref.width, CROP))
            checked.append(ref.size == im.size and np.array_equal(np.asarray(ref), np.asarray(im)))
        else:
            im.save(os.path.join(OUT, f"{n:02d}_content.png")); written += 1
    os.remove(tmp)
    print(f"written {written}; rows with a 07 sheet whose panels match pixel for pixel: {sum(checked)}/{len(checked)}")


if __name__ == "__main__":
    main()
