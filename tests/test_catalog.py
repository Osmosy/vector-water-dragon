"""Каталог: два шаблона, схема, маски, рисунки."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from waterdragon import catalog as catalog_mod
from waterdragon.catalog import all_templates, load, validate_graph
from waterdragon.render import template_dirs


def test_catalog_lists_every_template():
    items = all_templates()
    names = [t.name for t in items]
    assert names == ["T-001", "T-001b", "T-002", "T-003", "T-004"], names


def test_scale_and_xue_are_read():
    """Масштаб берётся из rules.scale_km графа, 穴 — внутри холста; проверяем по всем шаблонам."""
    for folder in template_dirs(Path(catalog_mod.ROOT)):
        item = load(folder.name)
        graph = json.loads((folder / "graph.json").read_text(encoding="utf-8"))
        assert list(item.scale_km) == list(graph["rules"]["scale_km"]), folder.name
        xue = item.xue
        assert 0.0 < xue[0] < 1.0 and 0.0 < xue[1] < 1.0, folder.name


def test_masks_are_binary_and_nonempty():
    from PIL import Image

    for folder in template_dirs(Path(catalog_mod.ROOT)):
        name = folder.name
        img = Image.open(folder / "mask.png").convert("L")
        assert img.size == (512, 512)
        values = set(img.getdata())
        assert values <= {0, 255}, name
        share = sum(1 for v in img.getdata() if v) / (512 * 512)
        assert 0.05 < share < 0.75, (name, share)


def test_drawing_is_valid_svg():
    import xml.etree.ElementTree as ET

    for folder in template_dirs(Path(catalog_mod.ROOT)):
        name = folder.name
        svg = folder / "drawing.svg"
        root = ET.parse(svg).getroot()
        assert root.tag.endswith("svg")


def test_xue_is_on_land_and_near_water():
    """穴 — точка на суше у воды: в самой точке сухо, вода — рядом, в пределах 90 px.

    Проверка родилась из ошибки: 穴, поставленная внутри водной «жемчужины», для фэншуй
    неверна, а по маске выглядит правдоподобно.
    """
    import numpy as np
    from PIL import Image

    for folder in template_dirs(Path(catalog_mod.ROOT)):
        name = folder.name
        mask = np.asarray(Image.open(folder / "mask.png").convert("L")) > 127
        x, y = load(name).xue
        px, py = int(x * 511), int(y * 511)
        assert not mask[py, px], f"{name}: 穴 стоит в воде"
        window = mask[max(0, py - 90):py + 91, max(0, px - 90):px + 91]
        assert window.any(), f"{name}: в 90 px от 穴 нет воды"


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


def test_meta_points_to_the_scan():
    """Рисунок теперь сверен с вырезкой: в meta должны быть лист и признак сверки."""
    for name in ("T-001", "T-002"):
        meta = load(name).meta
        assert meta["source"]["verified_against_scan"] is True, name
        assert meta["source"]["leaf"], name
        assert meta["source"]["crop"], name
        assert meta["examples_positive"]

def test_variant_suffix_is_allowed():
    """T-001b — второй вариант той же формы: два графа одной формы не должны получать разные номера."""
    assert catalog_mod.validate_graph({**load("T-001b").graph}) == []
    broken = load("T-001").graph
    bad = {**broken, "template": "T-0011"}
    assert any("T-xxx" in e for e in catalog_mod.validate_graph(bad))


def test_independent_arcs_touch_nothing(tmp_path):
    """Вложенные дуги 曲水朝堂格 не касаются русского контура: перемычка ломает смысл формы."""
    import numpy as np
    from waterdragon import render as render_mod

    graph = load("T-002").graph
    cfg = graph["rules"]["arcs"]
    assert cfg["independent"] is True

    def overlaps(g):
        main = render_mod.mask_from_graph(
            {**g, "edges": [e for e in g["edges"] if not e.get("independent")]}, 256)
        hits = 0
        for edge in [e for e in g["edges"] if e.get("independent")]:
            hits += int((render_mod.edge_mask(g, edge, 256) & main).sum())
        return hits

    assert overlaps(graph) == 0, "дуги не должны касаться внешнего русла"

    # если приварить первую дугу к руслу, проверка обязана это увидеть
    welded = json.loads(json.dumps(graph))
    for node in welded["nodes"]:
        if node["id"] == "a_l1_s":
            node["x"], node["y"] = 0.08, 0.62      # узел лежит на внешнем русле
    assert overlaps(welded) > 0
