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
    "qiandao-r10-c10": "c80a391e8e7ccc86cf4e14d1d3774ea34f6897eba6f49bdc754d6cc212b2cd3a",
    "taihu-r10-c10": "8aab2cb2fe724b0da97d8caadb9729ae763cc55ca1f4e0c89bdaaa09ae75fa1b",
    "xuanwu-r10-c10": "7baa716255bfd722f4a68546a4581506f6e8246e252b692d634005cb27ff95c7",
    "qiandao-r25-c10": "3c29795417525299e2d32d0990488593884f7098cb964d07858c7dd51f46b3ac",
    "chaohu-r10-c10": "5977e349cc17a216470cb8e4fc46f9bd110c01898584d3b882f7233dd58a1789",
    "hongze-r10-c10": "2370fd9be89aa2a654952ddf0897748c2fa0e2283775495307e3cf3a336f7156",
    "zhelin-r10-c10": "c468008a83d7b8dca014ed1f3fa259243622a887ba9f9cf4ff951638e7259567",
    "danjiangkou-r10-c10": "b28fdf785a07abae057a7ddbd0afd2783f1b5a996c44e7b66c8d7fa38885564b",
    "sanshandao-r5-c10": "1bfbc0d46158d41ad318756fc346cedc08ad3d7d9acdb7c038800c38696a9142",
    "tongli-r5-c10": "f6edbfc18a2b07407869fa2bb8f8ac96fbcfd258d0b983a63c699566f59795b4",
    "junshandao-r5-c10": "4332f1c952ea806fb57d4b4cc6ef5c485e3f997ad9c3c032399bd6e42d6b46c6",
    "venice-r5-c10": "7ebb4275e86c31a45ad20af87e04432b65ccd1043fbedd7da81c3d995876bf35",
    "strelka-r5-c10": "e5ba003bfe985f441ee4bff48b328245dfea9cf50c8a3f825c56cf425797a8ca",
}


def test_masks_are_committed_with_provenance():
    for name, digest in EXPECTED.items():
        folder = MASKS / name
        tif = folder / "water_mask.tif"
        assert tif.exists(), tif
        assert hashlib.sha256(tif.read_bytes()).hexdigest() == digest, name
        assert (folder / "silhouette.json").exists(), name
        assert tif.stat().st_size < 1_500_000, "маска 0/1 в сжатом TIFF — доли килобайта на тыс. px"


def test_probe_parse_point():
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    import text_scale_probe

    assert text_scale_probe.parse_point("30.24124,120.14048") == (30.24124, 120.14048)
