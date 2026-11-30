"""08_statistics.py on synthetic data with planted effects (no real data used)."""
import json
import os
import subprocess
import sys

import pandas as pd
import pytest
from synth import make

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "08_statistics.py")
TRUTH = {"colour": 0.0, "content": 0.03, "face": 0.02}
B = "2000"


def run08(gaps, masks, out, seed=None):
    cmd = [sys.executable, SCRIPT, "--gaps", gaps, "--masks-index", masks, "--out-dir", str(out),
           "--bootstrap", B, "--no-figures"]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    d = tmp_path_factory.mktemp("planted")
    gaps, masks = make(str(d / "data"), seed=1)
    run08(gaps, masks, d / "out")
    return d, gaps, masks


def test_planted_effects_recovered(planted):
    d, _, _ = planted
    p = pd.read_csv(d / "out" / "primary_gaps.csv")
    assert len(p) == 9
    for _, r in p.iterrows():
        assert abs(r.mean_gap - TRUTH[r.cue]) < 0.008, r.to_dict()
    covered = sum((r.ci_low <= TRUTH[r.cue] <= r.ci_high) for _, r in p.iterrows())
    assert covered >= 8, f"only {covered}/9 CIs cover the planted value"


def test_h1_h2_detected(planted):
    d, _, _ = planted
    h = pd.read_csv(d / "out" / "hypotheses.csv")
    assert h.H1.all() and h.H2.all() and not h.refuted.any()
    diffs = pd.read_csv(d / "out" / "h2_differences.csv")
    for _, r in diffs.iterrows():
        truth = -0.03 if r.comparison == "colour - content" else -0.02
        assert r.ci_high < 0 and abs(r["diff"] - truth) < 0.01
    assert json.load(open(d / "out" / "counts.json"))["H3"] == "H2 holds in 3/3 encoders"


def test_mixed_model_converges_and_recovers(planted):
    d, _, _ = planted
    for m in json.load(open(d / "out" / "counts.json"))["mixed_models"]:
        assert m["converged"]
        assert abs(m["coef_colour_vs_content"] - (-0.03)) < 0.01
        assert abs(m["coef_face_vs_content"] - (-0.01)) < 0.01


def test_counts_and_nan_drop(planted):
    d, _, _ = planted
    c = json.load(open(d / "out" / "counts.json"))
    assert c["dropped_nan_gap"]["total"] == 5
    s = pd.read_csv(d / "out" / "sensitivity.csv")
    assert set(s.analysis) == {"S1_second_variants", "S2_face_word_posthoc", "S3_faces_in_cited_figure",
                               "S4_strict_region_controls", "S5a_colour_blur_control_only",
                               "S5b_colour_noise_control_only", "S5c_colour_incl_unmatched", "S6_content_or_face_only"}


def test_reproducible_with_seed(planted, tmp_path):
    d, gaps, masks = planted
    run08(gaps, masks, tmp_path / "again")
    run08(gaps, masks, tmp_path / "seed1", seed=1)
    for f in ("primary_gaps.csv", "h2_differences.csv", "sensitivity.csv", "hypotheses.csv"):
        assert (d / "out" / f).read_bytes() == (tmp_path / "again" / f).read_bytes(), f
    assert (d / "out" / "primary_gaps.csv").read_bytes() != (tmp_path / "seed1" / "primary_gaps.csv").read_bytes()


@pytest.mark.parametrize("effects,branch", [
    ({"colour": 0.03, "content": 0.0, "face": 0.02}, "refuted_colour_ge_content"),
    ({"colour": 0.0, "content": 0.0, "face": 0.0}, "refuted_no_cue_above_0"),
])
def test_refutation_rule(tmp_path, effects, branch):
    gaps, masks = make(str(tmp_path / "data"), seed=7, effects=effects)
    out = run08(gaps, masks, tmp_path / "out")
    h = pd.read_csv(tmp_path / "out" / "hypotheses.csv")
    assert h[branch].all() and h.refuted.all() and not h.H2.any()
    assert "H2 holds in 0/3 encoders" in out
