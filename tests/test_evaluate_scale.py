"""Протокол: пиксель рядом с окном; сетка мельче исходной маски не мерит."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import evaluate as ev  # noqa: E402  (evaluate сам добавляет src в sys.path)
from waterdragon import catalog  # noqa: E402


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


def test_text_window_for_island_forms():
    t4 = catalog.load("T-004")
    assert ev.window_km_small_for(t4, 1.4) == 1.4
    assert round(1.4 * 1000 / 30.0) == 47
