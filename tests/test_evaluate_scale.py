"""Протокол: пиксель рядом с окном; сетка мельче маски не мерит; окно — из шага песков."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import evaluate as ev  # noqa: E402  (evaluate сам добавляет src в sys.path)
from waterdragon import catalog, overlay  # noqa: E402


def test_pixel_m_for():
    assert ev.pixel_m_for(1.4, 320) == 4.38
    assert ev.pixel_m_for(28.0, 320) == 87.5
    assert ev.pixel_m_for(16.8, 320) == 52.5


def test_grid_finer_than_mask_is_not_measured():
    """Окно 1,4 км на маске 30 м — 47×47 нативных пикселей, сетка 4,4 м: не мерит."""
    assert ev.scale_is_measured(1.4, 320, 30.0) is False
    assert ev.scale_is_measured(1.4, 47, 30.0) is False     # нативная сетка, но 47 < 100 px
    assert ev.scale_is_measured(1.4, 320, 5.0) is True
    assert ev.scale_is_measured(1.4, 320, 4.0) is True
    assert ev.scale_is_measured(28.0, 320, 30.0) is True


def test_cell_ten_mask_measures_text_window():
    """Маска 10 м (OSM water, --cell 10): окно 1,4 км = 140×140 нативных пикселей — мерка."""
    assert ev.scale_is_measured(1.4, 140, 10.0) is True
    assert ev.scale_is_measured(1.4, 320, 10.0) is False    # сетка 4,4 м мельче маски
    assert ev.MIN_NATIVE_PX == 100


def test_island_spacing_and_text_window():
    """Шаг между песками — не размер формы: окно = max(шаг) × factor / шаг островов."""
    t4, t1 = catalog.load("T-004"), catalog.load("T-001")
    assert ev.template_island_spacing(t4) == pytest.approx(0.14, abs=1e-3)
    assert ev.template_island_spacing(t1) == pytest.approx(0.248, abs=1e-3)
    assert ev.window_km_small_for(t4, 1.4) == 6.0    # 0,6 × 1,4 / 0,14
    assert ev.window_km_small_for(t1, 1.4) == 3.4    # 0,6 × 1,4 / 0,248
    assert ev.text_scale_for(t4, 6.0) == pytest.approx(0.503, abs=0.005)
    assert ev.text_scale_for(t1, 3.4) == pytest.approx(0.503, abs=0.005)


def test_hull_mask_limits_evaluation_area():
    """За краем рисунка — «неизвестно»: полное водой окно не занижает IoU формы."""
    tmpl = overlay.load_mask(catalog.load("T-004").mask_path, 140)
    hull = overlay.hull_mask(tmpl, pad=0.07)
    assert hull.sum() > tmpl.sum()
    water_all = np.ones((140, 140), dtype=bool)
    iou_plain, _ = overlay.metrics(tmpl, water_all)
    iou_hull, _ = overlay.metrics(tmpl, water_all, within=hull)
    assert iou_plain == pytest.approx(float(tmpl.mean()), abs=1e-3)
    assert iou_hull > 0.7


def test_island_tiles_centre_on_island():
    """Фон anchored: центр окна — остров, а не вода (иначе фон вырожден, медиана ~0)."""
    pytest.importorskip("rasterio")
    pytest.importorskip("shapely")
    water = np.ones((400, 400), dtype=bool)
    water[190:210, 190:210] = False          # остров 20×20 в центре
    centres = ev.island_centres(water, 10.0)
    assert len(centres) == 1
    assert centres[0] == pytest.approx((199.5, 199.5), abs=1.0)
    rng = np.random.default_rng(1)
    tiles = ev.island_tiles(water, 10.0, 1.4, 140, [], rng, 5)
    assert len(tiles) == 1
    assert ev.site_islands(tiles[0]).any()
    # старый фон (случайный центр окна) в этом окне острова не даёт
    corner = ev.window_around(water, 10.0, 1.4, 140, (370, 370))
    assert corner is not None and not ev.site_islands(corner).any()


def test_island_tiles_skip_edge_islands():
    """Остров у края маски: центр есть, но окно вокруг него не помещается — пропуск."""
    pytest.importorskip("rasterio")
    pytest.importorskip("shapely")
    water = np.ones((300, 300), dtype=bool)
    water[5:20, 5:20] = False
    assert len(ev.island_centres(water, 10.0)) == 1
    rng = np.random.default_rng(1)
    assert ev.island_tiles(water, 10.0, 1.4, 140, [], rng, 5) == []
    water[140:160, 140:160] = False          # второй остров в центре: окно помещается
    assert len(ev.island_tiles(water, 10.0, 1.4, 140, [], rng, 5)) == 1
