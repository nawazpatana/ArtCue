"""
Week 2, step 6: SAM 3 masks for cited content and faces.

What it does
  For every test annotation the LLM tagged CONTENT or FACE_BODY (data/processed/test_cues_llm.csv):
  - CONTENT: segments each item of the LLM noun phrase with SAM 3 (text prompt) and
    takes the union as the cited-content mask.
  - FACE_BODY: segments "face" with SAM 3. If the noun phrase names something that SAM 3
    finds (the cited figure), keeps only faces lying mostly inside it; otherwise keeps
    all faces (mode recorded).
  SAM 3 runs once per artwork and once per distinct prompt. Masks are resized to the
  512-px working image used by step 07.

  A mask is usable when its area is between MASK_MIN_AREA and MASK_MAX_AREA of the image
  (larger leaves no room for an area-matched control).

Inputs
  data/processed/test_cues_llm.csv, data/processed/artworks.csv (image_path), SAM 3 weights (gated on Hugging Face).
Outputs
  results/masks/<artwork>.npz        one boolean mask per prompt ("face", "boat", ...)
  results/masks_index.csv            one row per (annotation, cue): ann_id, artwork_id, cue,
                                 prompts, status, mode, area_frac
  results/masks_summary.json         counts per cue and status

Example
  python scripts/06_find_masks.py --limit-artworks 20      # smoke test
  python scripts/06_find_masks.py                          # all test artworks (resumable)

VERIFY ON THE GPU MACHINE: the SAM 3 calls in Sam3Wrapper match the installed package
(sam3 0.1.x README: build_sam3_image_model, Sam3Processor.set_image / set_text_prompt,
output keys "masks", "boxes", "scores").
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from PIL import Image

from artcue import common as C
from artcue import paths


class Sam3Wrapper:
    def __init__(self, device="cuda"):
        from sam3.model_builder import build_sam3_image_model          # VERIFY
        from sam3.model.sam3_image_processor import Sam3Processor       # VERIFY
        self.model = build_sam3_image_model()
        self.proc = Sam3Processor(self.model)
        self.device = device

    def masks(self, image: Image.Image, prompts: list[str], out_hw) -> dict[str, np.ndarray]:
        """Union of instance masks with score >= SAM_SCORE_MIN per prompt, at out_hw."""
        import torch
        state = self.proc.set_image(image)                               # VERIFY
        res = {}
        for p in prompts:
            with torch.no_grad():
                out = self.proc.set_text_prompt(state=state, prompt=p)   # VERIFY
            m, s = out["masks"], out["scores"]
            m = m.detach().float().cpu().numpy() if hasattr(m, "detach") else np.asarray(m, np.float32)
            s = s.detach().float().cpu().numpy() if hasattr(s, "detach") else np.asarray(s, np.float32)
            m = m.reshape(-1, *m.shape[-2:]) if m.size else np.zeros((0, *image.size[::-1]), np.float32)
            keep = s.reshape(-1) >= C.SAM_SCORE_MIN
            inst = [mi > 0.5 for mi in m[keep]]
            res[p] = [_resize_mask(mi, out_hw) for mi in inst]
        return res


def _resize_mask(m: np.ndarray, hw) -> np.ndarray:
    im = Image.fromarray(m.astype(np.uint8) * 255).resize((hw[1], hw[0]), Image.NEAREST)
    return np.asarray(im) > 127


def pkey(p: str) -> str:
    """npz-safe key for a prompt (prompts may contain '/', spaces, etc.)."""
    return "p_" + format(C.stable_seed("prompt", p), "08x")


def ckey(cue: str, prompts: str) -> str:
    return "cited_" + cue + "_" + format(C.stable_seed("cited", cue, prompts), "08x")


def union(ms, hw):
    out = np.zeros(hw, bool)
    for m in ms:
        out |= m
    return out


def area_status(mask: np.ndarray) -> tuple[str, float]:
    a = float(mask.mean())
    if a == 0:
        return "not_found", a
    if a < C.MASK_MIN_AREA:
        return "too_small", a
    if a > C.MASK_MAX_AREA:
        return "too_large", a
    return "ok", a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-artworks", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    C.set_seed()

    cues = pd.read_csv(paths.TEST_CUES)
    cues["ann_id"] = np.arange(len(cues))
    art = pd.read_csv(paths.ARTWORKS).set_index("artwork_id")
    todo = cues[(cues.llm_CONTENT == 1) | (cues.llm_FACE_BODY == 1)]
    ids = sorted(todo.artwork_id.unique())
    if args.limit_artworks:
        rng = np.random.default_rng(C.SEED)
        ids = sorted(rng.choice(sorted(cues.artwork_id.unique()), args.limit_artworks, replace=False))
        todo = todo[todo.artwork_id.isin(ids)]
    suffix = f"_limit{args.limit_artworks}" if args.limit_artworks else ""
    mdir = paths.MASKS_DIR + suffix
    os.makedirs(mdir, exist_ok=True)
    sam = Sam3Wrapper(args.device)

    rows, t0 = [], time.time()
    for n, aid in enumerate(ids):
        sub = todo[todo.artwork_id == aid]
        work = C.load_work_image(art.loc[aid, "image_path"])
        hw = work.shape[:2]
        prompts = {"face"} if (sub.llm_FACE_BODY == 1).any() else set()
        for np_ in sub.llm_noun_phrase:
            prompts.update(C.np_items(np_))
        path = os.path.join(mdir, C.safe_name(aid) + ".npz")
        if os.path.exists(path):  # resume
            z = np.load(path)
            have = {k: z[k] for k in z.files}
            missing = sorted(p for p in prompts if pkey(p) + "#union" not in have)
        else:
            have, missing = {}, sorted(prompts)
        if missing:
            sam_img = Image.fromarray(C.load_work_image(art.loc[aid, "image_path"], C.SAM_RES))
            got = sam.masks(sam_img, missing, hw)
            for p, inst in got.items():
                have[pkey(p) + "#union"] = union(inst, hw)
                for j, mi in enumerate(inst):
                    have[f"{pkey(p)}#{j}"] = mi
            np.savez_compressed(path, **have)

        def inst_of(p):
            return [v for k, v in have.items() if k.startswith(pkey(p) + "#") and not k.endswith("#union")]

        for _, r in sub.iterrows():
            items = C.np_items(r.llm_noun_phrase)
            if r.llm_CONTENT == 1:
                if not items:
                    st, a, mode = "no_noun_phrase", 0.0, ""
                else:
                    m = union([have[pkey(p) + "#union"] for p in items], hw)
                    st, a = area_status(m)
                    found = [p for p in items if have[pkey(p) + "#union"].any()]
                    mode = "all_items_found" if len(found) == len(items) else f"found_{len(found)}_of_{len(items)}"
                rows.append(dict(ann_id=r.ann_id, artwork_id=aid, cue="content", prompts=";".join(items),
                                 status=st, mode=mode, area_frac=round(a, 5)))
            if r.llm_FACE_BODY == 1:
                faces = inst_of("face")
                fig = union([have[pkey(p) + "#union"] for p in items if pkey(p) + "#union" in have], hw) if items else None
                if fig is not None and fig.any():
                    sel = [f for f in faces if (f & fig).sum() >= 0.5 * f.sum()]
                    mode = "faces_in_cited_figure" if sel else "no_face_in_cited_figure"
                else:
                    sel = faces
                    mode = "all_faces_no_figure_named" if not items else "all_faces_figure_not_found"
                m = union(sel, hw)
                st, a = area_status(m)
                rows.append(dict(ann_id=r.ann_id, artwork_id=aid, cue="face", prompts=";".join(items),
                                 status=st, mode=mode, area_frac=round(a, 5), n_faces=len(sel)))
            # store the final cited mask under a key that step 07 reads directly
            for row in rows[-2:]:
                if row["ann_id"] == r.ann_id and row["status"] == "ok":
                    key = ckey(row["cue"], row["prompts"])
                    row["mask_key"] = key
                    if key not in have:
                        if row["cue"] == "content":
                            have[key] = union([have[pkey(p) + "#union"] for p in items], hw)
                        else:
                            have[key] = m
        if any(k.startswith("cited_") for k in have):
            np.savez_compressed(path, **have)
        if n % 50 == 0:
            print(f"{n + 1}/{len(ids)} artworks, {time.time() - t0:.0f}s", flush=True)

    idx = pd.DataFrame(rows)
    idx.to_csv(os.path.join(paths.RESULTS, f"masks_index{suffix}.csv"), index=False)
    summ = {"artworks": len(ids), "seconds": round(time.time() - t0)}
    for cue, g in idx.groupby("cue"):
        summ[cue] = {"annotations": int(len(g)), "usable": int((g.status == "ok").sum()),
                     "status": g.status.value_counts().to_dict(), "mode": g["mode"].value_counts().to_dict(),
                     "area_frac_median_usable": float(g.loc[g.status == "ok", "area_frac"].median()) if (g.status == "ok").any() else None}
    C.write_json(os.path.join(paths.RESULTS, f"masks_summary{suffix}.json"), summ)
    print(summ)


if __name__ == "__main__":
    main()
