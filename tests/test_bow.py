"""Сторона изгиба русла: синтетическая дуга — точка внутри → concave, снаружи → convex."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from waterdragon.bow import STRAIGHT_KM, WINDOW_KM, bow_side  # noqa: E402


def _arc(radius_km: float, span_deg: float = 75.0, n: int = 160) -> np.ndarray:
    """Дуга окружности радиуса radius_km с центром в (0, 0), от -span до +span."""
    ang = np.radians(np.linspace(-span_deg, span_deg, n))
    return np.column_stack([radius_km * np.cos(ang), radius_km * np.sin(ang)])


def test_constants_declared_before_run():
    assert WINDOW_KM == 1.5
    assert STRAIGHT_KM == 5.0


def test_point_inside_arc_is_concave():
    """Точка внутри изгиба: центр кривизны с той же стороны → concave."""
    arc = _arc(1.2)
    res = bow_side(arc, (0.5, 0.0))
    assert res["bow_side"] == "concave"
    assert math.isclose(res["radius_km"], 1.2, abs_tol=0.05)


def test_point_outside_arc_is_convex():
    """Точка снаружи изгиба (выпуклый берег, 反弓) → convex."""
    arc = _arc(1.2)
    res = bow_side(arc, (2.2, 0.0))
    assert res["bow_side"] == "convex"
    assert math.isclose(res["radius_km"], 1.2, abs_tol=0.05)


def test_straight_line_is_straight():
    """Прямой участок: радиус больше 5 км (или не мерится) → straight."""
    line = np.column_stack([np.linspace(-4.0, 4.0, 81), np.zeros(81)])
    res = bow_side(line, (0.0, 0.4))
    assert res["bow_side"] == "straight"


def test_wide_arc_over_five_km_is_straight():
    """Пологий изгиб R = 8 км: формально кривая, но по порогу — прямой участок."""
    arc = _arc(8.0, span_deg=30.0, n=200)
    res = bow_side(arc, (7.0, 0.0))
    assert res["bow_side"] == "straight"
    assert res["radius_km"] > STRAIGHT_KM


def test_short_window_not_measured():
    """В окне меньше пяти точек — не измерено с причиной, а не выдуманное число."""
    line = np.column_stack([np.linspace(0.0, 1.0, 3), np.zeros(3)])
    res = bow_side(line, (0.5, 0.2))
    assert res["bow_side"] is None and "точек" in res["reason"]
