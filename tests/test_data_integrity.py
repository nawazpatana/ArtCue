"""Frozen annotation files and dated backups still match their CHECKSUMS.txt; every path in
artcue.paths exists or is an expected (not yet produced) output."""
import hashlib
import os

import pytest

from artcue import paths

CHECKSUM_DIRS = [paths.FROZEN_DIR, *paths.BACKUP_DIRS]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.mark.parametrize("folder", CHECKSUM_DIRS, ids=os.path.basename)
def test_checksums(folder):
    listing = os.path.join(folder, "CHECKSUMS.txt")
    if not os.path.exists(folder):
        pytest.skip(f"{folder} not on this machine (data is not in git)")
    entries = [ln.split(None, 1) for ln in open(listing).read().splitlines() if ln.strip()]
    assert entries, "empty CHECKSUMS.txt"
    for digest, name in entries:
        name = name.lstrip("*")
        assert sha256(os.path.join(folder, name)) == digest, f"{folder}/{name} changed"


def _path_constants():
    out = []
    for k, v in vars(paths).items():
        if k.isupper() and isinstance(v, str):
            out.append((k, v))
        elif k.isupper() and isinstance(v, list):
            out += [(f"{k}[{i}]", x) for i, x in enumerate(v)]
    return out


@pytest.mark.parametrize("name,path", _path_constants(), ids=lambda x: x if not str(x).startswith("/") else "")
def test_paths_exist_or_expected(name, path):
    assert os.path.isabs(path) and path.startswith(paths.ROOT), f"{name} outside ROOT"
    if path in paths.EXPECTED_OUTPUTS:
        return
    if not os.path.exists(paths.DATA):
        pytest.skip("data/ not on this machine")
    assert os.path.exists(path), f"{name} = {path} does not exist"
