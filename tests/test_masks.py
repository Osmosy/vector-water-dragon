"""Маски протокола и проба текстового масштаба: файлы на месте, хеши совпадают."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MASKS = ROOT / "masks"

EXPECTED = {
    "new-york-r5-c10": "ac5ebd145daab5260bd5cf1cbaa131757926d87b0f40dfb2b880f5e00cc3be99",
    "xihu-r5-c10": "39956de15110e3d7670316b8d06b53cf5a1c8113bd367d25d7ad9997129cb061",
}


def test_masks_are_committed_with_provenance():
    for name, digest in EXPECTED.items():
        folder = MASKS / name
        tif = folder / "water_mask.tif"
        assert tif.exists(), tif
        assert hashlib.sha256(tif.read_bytes()).hexdigest() == digest, name
        assert (folder / "silhouette.json").exists(), name
        assert tif.stat().st_size < 100_000, "маска 0/1 в сжатом TIFF — килобайты"


def test_probe_parse_point():
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    import text_scale_probe

    assert text_scale_probe.parse_point("30.24124,120.14048") == (30.24124, 120.14048)
