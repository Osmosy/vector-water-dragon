"""Каталог: два шаблона, схема, маски, рисунки."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from waterdragon import catalog as catalog_mod
from waterdragon.catalog import all_templates, load, validate_graph
from waterdragon.draw import TEMPLATES


def test_catalog_has_two_templates():
    items = all_templates()
    names = [t.name for t in items]
    assert names == ["T-001", "T-002"], names


def test_scale_and_xue_are_read():
    t1 = load("T-001")
    assert t1.scale_km == (10.0, 30.0)
    xue = t1.xue
    assert 0.0 < xue[0] < 1.0 and 0.0 < xue[1] < 1.0


def test_masks_are_binary_and_nonempty():
    from PIL import Image

    for name in TEMPLATES:
        folder = Path(catalog_mod.ROOT) / "templates" / name
        img = Image.open(folder / "mask.png").convert("L")
        assert img.size == (512, 512)
        values = set(img.getdata())
        assert values <= {0, 255}, name
        share = sum(1 for v in img.getdata() if v) / (512 * 512)
        assert 0.10 < share < 0.75, (name, share)


def test_drawing_is_valid_svg():
    import xml.etree.ElementTree as ET

    for name in TEMPLATES:
        svg = Path(catalog_mod.ROOT) / "templates" / name / "drawing.svg"
        root = ET.parse(svg).getroot()
        assert root.tag.endswith("svg")


def test_xue_sits_near_water():
    """穴 — точка на суше у воды: у T-001 это оконечность острова, у T-002 центр дуг.

    Поэтому проверяется не «вода в самой точке», а «вода рядом»: у зала T-002 остров
    радиусом 38 px, и вода начинается за ним.
    """
    import numpy as np
    from PIL import Image

    for name in TEMPLATES:
        folder = Path(catalog_mod.ROOT) / "templates" / name
        mask = np.asarray(Image.open(folder / "mask.png").convert("L")) > 127
        x, y = load(name).xue
        px, py = int(x * 511), int(y * 511)
        window = mask[max(0, py - 70):py + 71, max(0, px - 70):px + 71]
        assert window.size and window.any(), f"{name}: в 70 px от 穴 нет воды"
        share = window.mean()
        assert 0.2 < share < 0.98, (name, share)


def test_broken_graph_is_rejected(tmp_path):
    bad = {"template": "T-999", "version": 1, "nodes": [{"id": "a", "kind": "source",
                                                         "x": 0.5, "y": 0.1}],
           "edges": [], "rules": {"islands": {}}, "xue": {"x": 0.5, "y": 0.5}}
    errors = validate_graph(bad)
    assert any("nodes" in e for e in errors)
    assert any("scale_km" in e for e in errors)


def test_real_graph_passes_validation():
    for name in ("T-001", "T-002"):
        graph = json.loads((Path(catalog_mod.ROOT) / "templates" / name / "graph.json")
                           .read_text(encoding="utf-8"))
        assert validate_graph(graph) == []


def test_meta_marks_scan_not_verified():
    for name in ("T-001", "T-002"):
        meta = load(name).meta
        assert meta["source"]["verified_against_scan"] is False, \
            "сверки со сканом не было — и в meta это должно быть видно"
        assert meta["examples_positive"]
