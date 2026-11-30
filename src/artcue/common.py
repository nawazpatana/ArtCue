"""
Week 2, shared code for steps 05-07 (probes, masks, edits, gaps).

What it does
  Constants (paths are in artcue.paths), image preparation, image edits (colour, region blur/fill),
  control-region sampling, noun-phrase handling, encoder loading and probe I/O.
  Pure-numpy parts have no torch dependency so they can be unit-tested anywhere.

Conventions
  - Every image is resized so its longest side is WORK_RES (512) before any edit.
    Edits are applied to that unpadded image. Only at encoding time is it padded
    to a square (PAD_RGB) so CLIP's centre crop never cuts off part of the painting.
    05 uses exactly the same preparation, so probes see the same kind of input.
  - Emotion order is the canonical ArtEmis order (EMOTIONS).
  - Annotation IDs (ann_id) are the 0-based row numbers of data/processed/test_cues_llm.csv.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

from artcue import paths

# ---------------------------------------------------------------- constants
EMOTIONS = ["amusement", "awe", "contentment", "excitement",
            "anger", "disgust", "fear", "sadness", "something else"]
EMO_INDEX = {e: i for i, e in enumerate(EMOTIONS)}
SPLIT_ORDER = ["train", "val", "test"]

ENCODERS = {  # name -> Hugging Face id
    "clip_b32": "openai/clip-vit-base-patch32",
    "clip_l14": "openai/clip-vit-large-patch14",          # 224 px, as in the plan
    "siglip2": "google/siglip2-so400m-patch14-384",
}

WORK_RES = 512          # longest side of the working image (edits happen here)
SAM_RES = 1008          # longest side given to SAM 3
PAD_RGB = (124, 116, 104)  # ~ImageNet mean, used only for square padding at encode time
SEED = 20261130

# edit settings (fractions are of the working image's longest side)
BLUR_SIGMA_FRAC = 0.04      # content/face blur strength (about 20 px at 512)
FEATHER_FRAC = 0.01         # soft edge of region edits
MASK_MIN_AREA = 0.002       # region masks smaller than this are unusable
MASK_MAX_AREA = 0.50        # larger than this leaves no room for a matched control
N_REGION_CONTROLS = 5       # control regions per cited region (IECLA-style)
CONTROL_MAX_OVERLAP = 0.10  # max overlap of a control with the cited region (fraction of its area)
CONTROL_POS_TOL = 0.20      # allowed difference in normalised distance from image centre
SAM_SCORE_MIN = 0.5

FIGURE_FALLBACK = "all_faces"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def stable_seed(*parts) -> int:
    """Deterministic 32-bit seed from any strings/ints (same on every run)."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_name(artwork_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", artwork_id)


# ---------------------------------------------------------------- images
def load_work_image(path: str, longest: int = WORK_RES) -> np.ndarray:
    """RGB uint8 array resized so its longest side is `longest` (never upscaled
    above the original by more than needed for tiny images)."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = longest / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def pad_square(arr: np.ndarray, color=PAD_RGB) -> Image.Image:
    h, w = arr.shape[:2]
    n = max(h, w)
    out = np.empty((n, n, 3), dtype=np.uint8)
    out[:] = color
    y0, x0 = (n - h) // 2, (n - w) // 2
    out[y0:y0 + h, x0:x0 + w] = arr
    return Image.fromarray(out)


# ---------------------------------------------------------------- colour (sRGB <-> CIELAB, D65)
_M = np.array([[0.4124564, 0.3575761, 0.1804375],
               [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]])
_MINV = np.linalg.inv(_M)
_WHITE = np.array([0.95047, 1.0, 1.08883])


def _srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def rgb_to_lab(arr: np.ndarray) -> np.ndarray:
    xyz = _srgb_to_linear(arr.astype(np.float64) / 255.0) @ _M.T / _WHITE
    e, k = 216 / 24389, 24389 / 27
    f = np.where(xyz > e, np.cbrt(xyz), (k * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    e, k = 216 / 24389, 24389 / 27
    x = np.where(fx ** 3 > e, fx ** 3, (116 * fx - 16) / k)
    y = np.where(L > k * e, fy ** 3, L / k)
    z = np.where(fz ** 3 > e, fz ** 3, (116 * fz - 16) / k)
    xyz = np.stack([x, y, z], axis=-1) * _WHITE
    rgb = _linear_to_srgb(xyz @ _MINV.T)
    return np.clip(np.round(rgb * 255), 0, 255).astype(np.uint8)


def desaturate(arr: np.ndarray) -> np.ndarray:
    """Colour edit, main variant: luminance-preserving desaturation (CIELAB a*=b*=0)."""
    lab = rgb_to_lab(arr)
    lab[..., 1:] = 0
    return lab_to_rgb(lab)


def hue_rotate(arr: np.ndarray, degrees: float = 180.0) -> np.ndarray:
    """Colour edit, second variant: rotate hue in the a*b* plane, keeping L* and chroma."""
    lab = rgb_to_lab(arr)
    t = np.deg2rad(degrees)
    a, b = lab[..., 1].copy(), lab[..., 2].copy()
    lab[..., 1] = a * np.cos(t) - b * np.sin(t)
    lab[..., 2] = a * np.sin(t) + b * np.cos(t)
    return lab_to_rgb(lab)


def global_blur(arr: np.ndarray, radius: float) -> np.ndarray:
    if radius <= 0:
        return arr.copy()
    return np.asarray(Image.fromarray(arr).filter(ImageFilter.GaussianBlur(radius)))


def add_noise(arr: np.ndarray, std: float, seed: int) -> np.ndarray:
    """std in [0, 1] units of the 0..255 range."""
    if std <= 0:
        return arr.copy()
    rng = np.random.default_rng(seed)
    noisy = arr.astype(np.float32) / 255 + rng.normal(0, std, arr.shape).astype(np.float32)
    return np.clip(np.round(noisy * 255), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- region edits
def feather(mask: np.ndarray, frac: float = FEATHER_FRAC) -> np.ndarray:
    """Soft alpha in [0, 1] from a boolean mask."""
    r = max(1.0, frac * max(mask.shape))
    m = Image.fromarray((mask.astype(np.uint8) * 255))
    m = m.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(r))
    return np.asarray(m, dtype=np.float32) / 255.0


def region_blur(arr: np.ndarray, mask: np.ndarray, sigma_frac: float = BLUR_SIGMA_FRAC) -> np.ndarray:
    """Content/face edit, main variant: strong Gaussian blur inside the (feathered) mask."""
    blurred = global_blur(arr, sigma_frac * max(arr.shape[:2])).astype(np.float32)
    a = feather(mask)[..., None]
    return np.round(a * blurred + (1 - a) * arr.astype(np.float32)).astype(np.uint8)


def region_mean_fill(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Content/face edit, second variant: fill the (feathered) mask with the image mean colour."""
    mean = arr.reshape(-1, 3).mean(0).astype(np.float32)
    a = feather(mask)[..., None]
    return np.round(a * mean + (1 - a) * arr.astype(np.float32)).astype(np.uint8)


REGION_EDITS = {"blur": region_blur, "meanfill": region_mean_fill}
COLOUR_EDITS = {"desat": desaturate, "huerot": hue_rotate}


def _centre_dist(ys, xs, h, w) -> float:
    cy, cx = ys.mean() / h - 0.5, xs.mean() / w - 0.5
    return float(np.hypot(cy, cx) / np.hypot(0.5, 0.5))


def sample_control_masks(mask: np.ndarray, avoid: np.ndarray, k: int, seed: int,
                         max_tries: int = 400) -> tuple[list[np.ndarray], str]:
    """IECLA-style matched controls: translate the cited mask's exact shape (so area is
    matched) to places that overlap the cited/avoid region by at most CONTROL_MAX_OVERLAP
    and lie at a similar distance from the image centre (position matched).
    If no shape shift fits, falls back to sample_area_matched_controls (area-matched blobs).
    Returns (masks, mode) where mode is 'matched', 'relaxed_position', 'area_matched_blobs'
    or 'insufficient'."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return [], "insufficient"
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    crop = mask[y0:y1 + 1, x0:x1 + 1]
    ch, cw = crop.shape
    if ch >= h and cw >= w:
        return sample_area_matched_controls(mask, avoid, k, seed)
    area = crop.sum()
    d0 = _centre_dist(ys, xs, h, w)
    rng = np.random.default_rng(seed)
    for mode, tol in (("matched", CONTROL_POS_TOL), ("relaxed_position", None)):
        found: list[np.ndarray] = []
        for _ in range(max_tries):
            ty = int(rng.integers(0, h - ch + 1))
            tx = int(rng.integers(0, w - cw + 1))
            cand = np.zeros_like(mask, dtype=bool)
            cand[ty:ty + ch, tx:tx + cw] = crop
            if (cand & avoid).sum() > CONTROL_MAX_OVERLAP * area:
                continue
            if tol is not None:
                cy, cx = np.nonzero(cand)
                if abs(_centre_dist(cy, cx, h, w) - d0) > tol:
                    continue
            if any((cand & f).sum() > 0.5 * area for f in found):
                continue  # keep the k controls reasonably distinct
            found.append(cand)
            if len(found) == k:
                return found, mode
        if len(found) >= 2:
            return found, mode
    # no position-matched shape shift exists: fall back to area-matched blob regions
    return sample_area_matched_controls(mask, avoid, k, seed)


CONTROL_BLOB_GAP_FRAC = 0.02     # fallback controls keep this distance (fraction of longest side) from `avoid`
CONTROL_BLOB_SIGMA_FRAC = 0.05   # smoothness of the random field that shapes the fallback blobs


def sample_area_matched_controls(mask: np.ndarray, avoid: np.ndarray, k: int, seed: int) -> tuple[list[np.ndarray], str]:
    """Fallback controls when no shape shift fits: k blob-shaped regions of the cited mask's
    area (A pixels) in the uncited image. allowed = NOT (avoid dilated by CONTROL_BLOB_GAP_FRAC
    of the longest side); each control thresholds a smooth random field (Gaussian noise,
    sigma = CONTROL_BLOB_SIGMA_FRAC of the longest side), set to -inf outside `allowed`, at its
    A-th largest value, so it has ~A pixels and zero overlap with `avoid`.
    Returns (masks, 'area_matched_blobs') or ([], 'insufficient') if `allowed` is smaller than A."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    h, w = mask.shape
    n = max(h, w)
    A = int(mask.sum())
    allowed = distance_transform_edt(~avoid.astype(bool)) > CONTROL_BLOB_GAP_FRAC * n
    if A == 0 or allowed.sum() < A:
        return [], "insufficient"
    out = []
    for j in range(k):
        rng = np.random.default_rng(stable_seed(seed, j))
        field = gaussian_filter(rng.standard_normal((h, w)), CONTROL_BLOB_SIGMA_FRAC * n)
        field[~allowed] = -np.inf
        thr = np.partition(field.ravel(), -A)[-A]
        out.append(field >= thr)
    return out, "area_matched_blobs"


# ---------------------------------------------------------------- noun phrases
PRONOUNS = {"he": "man", "him": "man", "his": "man",
            "she": "woman", "her": "woman",
            "they": "people", "them": "people", "their": "people"}
EMPTY_NP = {"", "empty", "none", "n/a", "na", "-", "--"}


def np_items(phrase) -> list[str]:
    """Split a noun-phrase cell into normalised items (';' or ','), map whole-item
    pronouns to figure words, drop 'empty'/blank, keep order, dedupe."""
    if phrase is None or (isinstance(phrase, float) and np.isnan(phrase)):
        return []
    out = []
    for raw in re.split(r"[;,]", str(phrase)):
        t = re.sub(r"\s+", " ", raw.strip().lower())
        t = re.sub(r"^(the|a|an) ", "", t)
        if t in EMPTY_NP:
            continue
        t = PRONOUNS.get(t, t)
        if t not in out:
            out.append(t)
    return out


def load_face_words(path: str = paths.FACE_WORDS) -> set[str]:
    with open(path) as f:
        return {w.strip().lower() for w in re.split(r"[,\n]", f.read()) if w.strip()}


def has_face_word(text: str, words: set[str]) -> bool:
    toks = re.findall(r"[a-z]+", str(text).lower())
    return any(t in words for t in toks)


# ---------------------------------------------------------------- encoders and probes (torch)
@dataclass
class Encoder:
    name: str
    model: object
    processor: object
    device: str

    def features(self, images: list[Image.Image], batch: int = 64) -> np.ndarray:
        """L2-normalised image features (float32) for PIL images that are already square."""
        import torch
        outs = []
        for i in range(0, len(images), batch):
            px = self.processor(images=images[i:i + batch], return_tensors="pt")["pixel_values"]
            px = px.to(self.device, dtype=torch.float16)
            with torch.no_grad():
                f = self.model.get_image_features(pixel_values=px)
                f = torch.nn.functional.normalize(f.float(), dim=-1)
            outs.append(f.cpu().numpy())
        return np.concatenate(outs) if outs else np.zeros((0, 0), np.float32)


def load_encoder(name: str, device: str = "cuda") -> Encoder:
    import torch
    from transformers import AutoModel, AutoProcessor
    hf = ENCODERS[name]
    model = AutoModel.from_pretrained(hf, torch_dtype=torch.float16).to(device).eval()
    processor = AutoProcessor.from_pretrained(hf)
    return Encoder(name, model, processor, device)


def encode_arrays(enc: Encoder, arrays: list[np.ndarray], batch: int = 64) -> np.ndarray:
    return enc.features([pad_square(a) for a in arrays], batch=batch)


def load_probe(name: str):
    """Returns (W [d, 9], b [9]) as float32 numpy, plus the saved metadata."""
    import torch
    ck = torch.load(os.path.join(paths.PROBES_DIR, f"{name}.pt"), map_location="cpu")
    return ck["weight"].numpy().T.astype(np.float32), ck["bias"].numpy().astype(np.float32), ck["meta"]


def probe_probs(feats: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    z = feats @ W + b
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
