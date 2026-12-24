"""Признаки правил трактата по маске воды: охват 朝抱 и замкнутая суша."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import rules as rules_mod  # noqa: E402


def ring_mask(size: int = 61, r_in: float = 10.0, r_out: float = 14.0) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(xx - size // 2, yy - size // 2)
    return (r >= r_in) & (r <= r_out)


def test_coverage_inside_ring_is_full():
    """Точка внутри кольца воды: все 360° направлений упираются в воду."""
    water = ring_mask()
    # pixel_m = 200 м → полоса 2.0–2.8 км = 10–14 px: ровно кольцо
    prof = rules_mod.coverage_profile(water, 200.0, 30.0, 30.0, (2.0, 2.8))
    assert prof["coverage_deg"] == 360.0
    assert prof["span_deg"] == 360.0


def test_coverage_on_outside_bank_is_partial():
    """Точка снаружи кольца: вода только с одной стороны — охват меньше половины."""
    water = ring_mask()
    prof = rules_mod.coverage_profile(water, 200.0, 30.0 + 16.0, 30.0, (0.4, 3.0))
    assert 0.0 < prof["coverage_deg"] < 180.0


def test_enclosed_land_finds_the_inside():
    """Внутренность кольца — суша, не связанная с рамкой; снаружи — связана."""
    water = ring_mask()
    inside = rules_mod.enclosed_land(water)
    assert inside[30, 30]
    assert not inside[0, 0]
    assert not inside[30, 30 + 14]
