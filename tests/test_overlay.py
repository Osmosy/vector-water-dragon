"""Наложение: IoU и chamfer, поиск подобия, точка 穴."""

from __future__ import annotations

import numpy as np
import pytest

from waterdragon import overlay


def _disc(size: int = 128, cx: float = 0.5, cy: float = 0.5, r: float = 0.2) -> np.ndarray:
    xs = (np.arange(size) + 0.5) / size
    ys = (np.arange(size) + 0.5) / size
    return ((xs[None, :] - cx) ** 2 + (ys[:, None] - cy) ** 2) <= r * r


def test_iou_of_identical_masks_is_one():
    mask = _disc()
    iou, chamfer = overlay.metrics(mask, mask)
    assert iou == pytest.approx(1.0, abs=1e-9)
    assert chamfer == pytest.approx(0.0, abs=1e-9)


def test_iou_of_disjoint_masks_is_zero():
    a = _disc(cx=0.25)
    b = _disc(cx=0.75)
    iou, chamfer = overlay.metrics(a, b)
    assert iou == 0.0
    assert chamfer > 1.0


def test_chamfer_grows_with_distance():
    a = _disc(cx=0.45)
    near = _disc(cx=0.50)
    far = _disc(cx=0.60)
    _, chamfer_near = overlay.metrics(a, near)
    _, chamfer_far = overlay.metrics(a, far)
    assert chamfer_near < chamfer_far


def test_fit_finds_identity_on_own_mask():
    mask = _disc(size=128, r=0.15)
    site = _disc(size=128, r=0.15)
    found = overlay.fit(mask, site, xue=(0.5, 0.5), angle_step=45.0, top=1)
    assert found.iou > 0.85, found.iou
    assert abs(found.scale - 1.0) <= 0.12


def test_fit_moves_xue_with_transform():
    mask = _disc(size=128, r=0.15)
    site = _disc(size=128, r=0.15)
    found = overlay.fit(mask, site, xue=(0.5, 0.5), angle_step=90.0, top=1)
    size = 128
    x, y = found.xue_xy
    assert 0 <= x < size and 0 <= y < size
    # при совпадении масок 穴 обязан остаться около центра
    assert abs(x - size / 2) < size * 0.2 and abs(y - size / 2) < size * 0.2
