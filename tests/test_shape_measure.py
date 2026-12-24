"""Мера по устройству формы: пять чисел листа 21 на синтетической маске."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import shape_measure as sm  # noqa: E402


def _blank(size: int = 100) -> np.ndarray:
    """Вода везде (True); острова вырежем False."""
    return np.ones((size, size), dtype=bool)


def test_island_objects_pca_elongation_and_axis():
    water = _blank()
    water[10:60, 45:55] = False              # вертикальный остров 10 × 50
    objs = sm.island_objects(~water, km_per_px=0.01)
    assert len(objs) == 1
    obj = objs[0]
    assert obj["elongation"] is not None and obj["elongation"] >= 4.0
    assert obj["axis_deg"] in (0.0, 90.0) or obj["axis_deg"] == 90.0
    assert math.isclose(obj["cx"], 49.5, abs_tol=0.6)
    assert math.isclose(obj["cy"], 34.5, abs_tol=0.6)


def test_shape_numbers_axis_to_xue_and_spacing():
    size = 100
    water = _blank(size)                      # 1 км окно, 100 px → 0,01 км/px
    water[5:30, 47:53] = False                # остров сверху по оси (к 穴)
    water[55:63, 25:33] = False               # мелкий остров слева снизу
    from evaluate import site_islands
    islands = site_islands(water)
    nums = sm.shape_numbers(islands, water, km_per_px=0.01, forward_deg=90.0)
    # вытянутый один (< 3) → основная мера не измерена
    assert nums["elongated_n"] == 1
    assert nums["axis_measured"] is False and nums["axis_share"] is None
    # сектора: сверху (север) и слева снизу → 2 сектора
    assert nums["sectors8"] == 2
    # 穴 в центре — вода, не остров
    assert nums["on_island"] is False and nums["lake_round"] == 0
    # расстояние между центрами (49.5, 17) и (28.5, 58.5) → 0,465 км
    assert nums["spacing_km"] == 0.465
    assert nums["spacing_ok"] == 1


def test_axis_share_needs_three_elongated():
    size = 100
    water = _blank(size)
    # три вертикальных острова на одной оси x = 49.5 → все смотрят на 穴
    water[5:25, 47:53] = False
    water[33:45, 47:53] = False
    water[70:95, 47:53] = False
    from evaluate import site_islands
    islands = site_islands(water)
    nums = sm.shape_numbers(islands, water, km_per_px=0.01)
    assert nums["elongated_n"] == 3 and nums["axis_measured"] is True
    assert nums["axis_share"] == 1.0


def test_spacing_range_is_half_li_to_li():
    """半里–里: 清里 576 м → 0,288–0,576 км; округлённо 0,28–0,58."""
    assert sm.SPACING_KM == (0.28, 0.58)
    assert sm.MIN_ELONGATED == 3


def test_snap_to_island():
    from evaluate import snap_to_island, site_islands

    water = _blank(400)
    water[195:200, 195:200] = False           # остров 5×5 в центре
    # точка на острове → сдвиг 0
    px, shift = snap_to_island(water, 10.0, (197.0, 197.0))
    assert shift == 0.0
    # точка в 4 px (40 м) от острова → сдвиг 40 м, на сушу (199, 197)
    px, shift = snap_to_island(water, 10.0, (203.0, 197.0))
    assert shift == 40.0 and px == (199.0, 197.0)
    # в 20 px (200 м) → дальше 50 м, точка не сдвигается
    px, shift = snap_to_island(water, 10.0, (220.0, 197.0))
    assert shift is None and px == (220.0, 197.0)
    assert site_islands(water).any()


def test_bar_behind_transverse_rear():
    size = 100
    water = _blank(size)
    water[80:88, 20:80] = False               # горизонтальный остров снизу, 60 × 8
    from evaluate import site_islands
    islands = site_islands(water)
    # 朝 = вниз (90°); «позади» = вверх. Остров снизу — спереди, не позади
    assert sm.shape_numbers(islands, water, 0.01, forward_deg=90.0)["bar_behind"] == 0
    # 朝 = вверх (270°); «позади» = вниз; остров поперёк (ось 0° против 270° → 90°) → 1
    assert sm.shape_numbers(islands, water, 0.01, forward_deg=270.0)["bar_behind"] == 1


def test_lake_round_and_spacing_single_island():
    size = 100
    water = _blank(size)
    from evaluate import site_islands
    water[45:56, 44:57] = False               # остров в центре (穴 на острове)
    islands = site_islands(water)
    nums = sm.shape_numbers(islands, water, 0.01)
    assert nums["on_island"] is True
    assert nums["water_ring"] == 1.0
    assert nums["lake_round"] == 1
    assert nums["spacing_km"] is None and nums["spacing_ok"] == 0


def test_forward_axis_from_template():
    from waterdragon import catalog

    tpl = catalog.load("T-004")
    deg = sm.forward_axis(tpl, 320, 0.0)
    assert 0.0 <= deg < 360.0
