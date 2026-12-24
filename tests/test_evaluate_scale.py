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
