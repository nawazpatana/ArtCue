"""Area-matched fallback controls (common.sample_area_matched_controls)."""
import numpy as np

from artcue import common as C


def _big_mask(h=300, w=400):
    """A cited mask whose bounding box spans the image, so no shape shift can fit."""
    m = np.zeros((h, w), bool)
    m[10:290, 10:60] = True      # left bar
    m[10:60, 10:390] = True      # top bar
    m[240:290, 340:390] = True   # far corner blob
    return m


def test_fallback_area_overlap_reproducible():
    mask = _big_mask()
    avoid = mask.copy()
    k, A = 5, int(mask.sum())
    ctrls, mode = C.sample_area_matched_controls(mask, avoid, k, seed=123)
    assert mode == "area_matched_blobs"
    assert len(ctrls) == k
    for c in ctrls:
        assert c.shape == mask.shape and c.dtype == bool
        assert abs(int(c.sum()) - A) <= 0.01 * A
        assert not (c & avoid).any()
    again, _ = C.sample_area_matched_controls(mask, avoid, k, seed=123)
    assert all(np.array_equal(a, b) for a, b in zip(ctrls, again))
    other, _ = C.sample_area_matched_controls(mask, avoid, k, seed=124)
    assert not all(np.array_equal(a, b) for a, b in zip(ctrls, other))


def test_fallback_insufficient_when_no_room():
    mask = np.zeros((100, 100), bool)
    mask[:, :60] = True
    ctrls, mode = C.sample_area_matched_controls(mask, mask, 5, seed=1)
    assert (ctrls, mode) == ([], "insufficient")


def test_sample_control_masks_uses_fallback():
    mask = _big_mask()
    ctrls, mode = C.sample_control_masks(mask, mask, C.N_REGION_CONTROLS, seed=7)
    assert mode == "area_matched_blobs" and len(ctrls) == C.N_REGION_CONTROLS


def test_sample_control_masks_shift_unchanged_for_small_mask():
    mask = np.zeros((200, 200), bool)
    mask[90:110, 20:40] = True
    ctrls, mode = C.sample_control_masks(mask, mask, C.N_REGION_CONTROLS, seed=7)
    assert mode in ("matched", "relaxed_position")
    assert all(int(c.sum()) == int(mask.sum()) for c in ctrls)
