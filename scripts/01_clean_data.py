"""
Week 1, step 1: clean the ArtEmis subset and add the flags the experiment needs.

What it does
  - checks every image opens and is large enough
  - finds near-duplicate paintings (64-bit dHash) and removes copies that leak across splits
  - computes a colourfulness score per artwork (Hasler & Suesstrunk, 2003) and flags near black-and-white images
  - flags empty, very short or probably non-English explanations
  - computes emotion entropy across viewers per artwork
  - marks "something else" annotations (kept for training, left out of the cue analysis)

Outputs (in --out-dir)
  annotations_clean.csv   every input row + flags + a `keep` column
  artworks.csv            one row per artwork: size, hash, colourfulness, entropy, split
  cleaning_report.json    counts for the paper's data section

Example
  python scripts/01_clean_data.py --csv artemis_subset.csv --image-root /data/wikiart --out-dir data/processed/
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

SPLIT_ORDER = {"train": 0, "val": 1, "validation": 1, "test": 2}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="annotation CSV, one row per viewer annotation")
    p.add_argument("--image-root", required=True, help="folder holding the images")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--style-col", default="art_style")
    p.add_argument("--painting-col", default="painting")
    p.add_argument("--emotion-col", default="emotion")
    p.add_argument("--text-col", default="utterance")
    p.add_argument("--split-col", default="split", help="train / val / test")
    p.add_argument("--image-col", default=None,
                   help="optional column with a relative image path; otherwise <style>/<painting>.jpg")
    p.add_argument("--ext", default=".jpg")
    p.add_argument("--min-side", type=int, default=128, help="drop images smaller than this (pixels)")
    p.add_argument("--min-words", type=int, default=3)
    p.add_argument("--dup-hamming", type=int, default=4,
                   help="dHash Hamming distance at or below which two images count as duplicates")
    p.add_argument("--bw-colourfulness", type=float, default=10.0,
                   help="colourfulness below this marks a near black-and-white artwork")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    return p.parse_args()


def dhash64(img):
    g = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def colourfulness(img):
    """Hasler & Suesstrunk (2003) colourfulness metric on a downsized RGB copy."""
    im = img.convert("RGB")
    im.thumbnail((256, 256))
    a = np.asarray(im, dtype=np.float64)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    std = np.sqrt(rg.std() ** 2 + yb.std() ** 2)
    mean = np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return float(std + 0.3 * mean)


def inspect_image(path):
    out = {"path": path, "opens": False, "width": np.nan, "height": np.nan,
           "dhash": np.nan, "colourfulness": np.nan, "error": ""}
    try:
        with Image.open(path) as im:
            im.load()
            out["width"], out["height"] = im.size
            out["dhash"] = dhash64(im)
            out["colourfulness"] = colourfulness(im)
            out["opens"] = True
    except FileNotFoundError:
        out["error"] = "missing"
    except (UnidentifiedImageError, OSError) as e:
        out["error"] = f"unreadable: {e.__class__.__name__}"
    return out


def find_duplicate_groups(hashes, max_dist):
    """Union-find over all pairs with Hamming distance <= max_dist (vectorised, chunked)."""
    n = len(hashes)
    h = np.array(hashes, dtype=np.uint64)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    chunk = 512
    for s in range(0, n, chunk):
        block = h[s:s + chunk]
        x = np.bitwise_xor(block[:, None], h[None, :])
        dist = np.bitwise_count(x)
        ii, jj = np.nonzero(dist <= max_dist)
        for i, j in zip(ii + s, jj):
            if j > i:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    return np.array([find(i) for i in range(n)])


def looks_non_english(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return True
    ascii_share = sum(c.isascii() for c in letters) / len(letters)
    return ascii_share < 0.9


def entropy(counts):
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def main():
    a = parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    df = pd.read_csv(a.csv)
    n_rows = len(df)
    for c in [a.style_col, a.painting_col, a.emotion_col, a.text_col, a.split_col]:
        if c not in df.columns:
            raise SystemExit(f"Column '{c}' not found. Columns are: {list(df.columns)}")

    df["artwork_id"] = df[a.style_col].astype(str) + "/" + df[a.painting_col].astype(str)
    if a.image_col:
        df["image_path"] = df[a.image_col].map(lambda p: os.path.join(a.image_root, str(p)))
    else:
        df["image_path"] = df["artwork_id"].map(lambda k: os.path.join(a.image_root, k + a.ext))

    # an artwork must sit in exactly one split
    split_per_art = df.groupby("artwork_id")[a.split_col].nunique()
    multi = split_per_art[split_per_art > 1]
    if len(multi):
        print(f"WARNING: {len(multi)} artworks appear in more than one split; they will be dropped.")

    # ---- images ----
    arts = df.groupby("artwork_id").agg(image_path=("image_path", "first"),
                                         split=(a.split_col, "first")).reset_index()
    print(f"Inspecting {len(arts)} images with {a.workers} workers ...")
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        info = list(ex.map(inspect_image, arts["image_path"], chunksize=64))
    info = pd.DataFrame(info).drop(columns=["path"])
    arts = pd.concat([arts.reset_index(drop=True), info], axis=1)
    arts["too_small"] = arts["opens"] & (arts[["width", "height"]].min(axis=1) < a.min_side)
    arts["multi_split"] = arts["artwork_id"].isin(multi.index)

    # ---- near duplicates ----
    ok = arts[arts["opens"]].copy()
    groups = find_duplicate_groups(ok["dhash"].astype("uint64").tolist(), a.dup_hamming)
    ok["dup_group"] = groups
    ok["split_rank"] = ok["split"].map(lambda s: SPLIT_ORDER.get(str(s).lower(), 3))
    ok["dup_group_size"] = ok.groupby("dup_group")["artwork_id"].transform("size")
    # within a group spanning splits, keep the copy in the earliest split (train first), drop the rest
    first_rank = ok.groupby("dup_group")["split_rank"].transform("min")
    spans = ok.groupby("dup_group")["split_rank"].transform("nunique") > 1
    ok["dup_leak"] = spans & (ok["split_rank"] > first_rank)
    arts = arts.merge(ok[["artwork_id", "dup_group", "dup_group_size", "dup_leak"]], on="artwork_id", how="left")
    arts["dup_leak"] = arts["dup_leak"].fillna(False).astype(bool)

    arts["near_bw"] = arts["colourfulness"] < a.bw_colourfulness

    # ---- per-artwork emotion entropy ----
    ent = (df.groupby("artwork_id")[a.emotion_col]
             .apply(lambda s: entropy(s.value_counts().to_numpy(dtype=float)))
             .rename("emotion_entropy"))
    arts = arts.merge(ent, on="artwork_id", how="left")

    arts["drop_artwork"] = (~arts["opens"]) | arts["too_small"] | arts["dup_leak"] | arts["multi_split"]

    # ---- text ----
    text = df[a.text_col].fillna("").astype(str).str.strip()
    df["n_words"] = text.str.split().str.len().fillna(0).astype(int)
    df["text_empty"] = text.eq("")
    df["text_short"] = (~df["text_empty"]) & (df["n_words"] < a.min_words)
    df["text_non_english"] = (~df["text_empty"]) & text.map(looks_non_english)
    df["something_else"] = df[a.emotion_col].astype(str).str.lower().str.replace("_", " ").eq("something else")

    df = df.merge(arts[["artwork_id", "drop_artwork", "near_bw", "colourfulness", "emotion_entropy"]],
                  on="artwork_id", how="left")
    df["keep"] = ~(df["drop_artwork"] | df["text_empty"] | df["text_short"] | df["text_non_english"])
    df["in_cue_analysis"] = df["keep"] & ~df["something_else"]

    # ---- save ----
    df.to_csv(os.path.join(a.out_dir, "annotations_clean.csv"), index=False)
    arts.to_csv(os.path.join(a.out_dir, "artworks.csv"), index=False)

    report = {
        "input_rows": int(n_rows),
        "artworks": int(len(arts)),
        "artworks_missing_or_unreadable": int((~arts["opens"]).sum()),
        "artworks_too_small": int(arts["too_small"].sum()),
        "artworks_in_multiple_splits": int(arts["multi_split"].sum()),
        "duplicate_groups_size_gt1": int(arts.loc[arts["dup_group_size"] > 1, "dup_group"].nunique()),
        "artworks_dropped_cross_split_duplicate": int(arts["dup_leak"].sum()),
        "artworks_near_black_and_white": int(arts["near_bw"].sum()),
        "annotations_empty_text": int(df["text_empty"].sum()),
        "annotations_short_text": int(df["text_short"].sum()),
        "annotations_non_english": int(df["text_non_english"].sum()),
        "annotations_something_else": int(df["something_else"].sum()),
        "annotations_kept": int(df["keep"].sum()),
        "annotations_in_cue_analysis": int(df["in_cue_analysis"].sum()),
        "kept_by_split": {str(k): int(v) for k, v in df[df["keep"]][a.split_col].value_counts().items()},
        "colourfulness_quantiles": {str(q): round(float(v), 2) for q, v in
                                    arts["colourfulness"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).items()},
        "settings": vars(a),
    }
    with open(os.path.join(a.out_dir, "cleaning_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "settings"}, indent=2))


if __name__ == "__main__":
    main()
