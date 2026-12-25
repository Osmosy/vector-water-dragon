"""Сторона изгиба русла (反弓) для точки — `bow_side`.

Объявлено до прогона в `docs/evaluation.md` (раздел «Кандидаты Цзяннаня и Венеция —
объявление до прогона», 24.12.2026):

- осевая линия русла в пределах ±1,5 км по дуге от ближайшей к точке позиции русла;
- по точкам окна (не меньше 5) — окружность наименьших квадратов (метод Касы),
  радиус R = 1/|κ|;
- `straight` — R > 5,0 км (|κ| < 0,2 км⁻¹);
- `concave` — точка на вогнутом берегу (центр кривизны с той же стороны русла, что и точка);
- `convex` — точка на выпуклом берегу (центр кривизны с противоположной стороны; 反弓水).

Координаты — в километрах в любой плоской системе (для градусов — локальная проекция
 x = Δlon · 111,320 · cos φ₀, y = Δlat · 110,574).
"""

from __future__ import annotations

import math

import numpy as np

WINDOW_KM = 1.5        # ± окно по дуге от ближайшей к точке позиции русла
STRAIGHT_KM = 5.0      # R > 5,0 км → прямой участок (|κ| < 0,2 км⁻¹)
MIN_POINTS = 5         # меньше пяти точек окна — кривизна не мерится


def _prepare(polyline: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(polyline, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
        raise ValueError("осевая линия — массив N×2 (км), N ≥ 2")
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    return pts, cum


def _at(pts: np.ndarray, cum: np.ndarray, s: float) -> np.ndarray:
    return np.array([float(np.interp(s, cum, pts[:, 0])),
                     float(np.interp(s, cum, pts[:, 1]))])


def _nearest(pts: np.ndarray, cum: np.ndarray, p: np.ndarray) -> tuple[float, np.ndarray, float]:
    """Ближайшая к p точка ломаной: (дуговая координата, точка, расстояние) в км."""
    best_s, best_q, best_d = 0.0, pts[0], float(np.hypot(*(pts[0] - p)))
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        ab = b - a
        denom = float(ab @ ab)
        if denom <= 1e-18:
            continue
        t = float(np.clip(((p - a) @ ab) / denom, 0.0, 1.0))
        q = a + ab * t
        d = float(np.hypot(*(q - p)))
        if d < best_d:
            best_s = float(cum[i] + t * math.sqrt(denom))
            best_q, best_d = q, d
    return best_s, best_q, best_d


def _fit_circle(points: np.ndarray) -> tuple[np.ndarray | None, float | None]:
    """Окружность наименьших квадратов (Kasa): центр и радиус R."""
    x, y = points[:, 0], points[:, 1]
    a = np.column_stack([2.0 * x, 2.0 * y, np.ones(len(points))])
    b = x * x + y * y
    try:
        sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    except np.linalg.LinAlgError:
        return None, None
    cx, cy, c = (float(v) for v in sol)
    r2 = c + cx * cx + cy * cy
    if not math.isfinite(r2) or r2 <= 0.0:
        return None, None
    return np.array([cx, cy]), math.sqrt(r2)


def bow_side(polyline_km, point_km, *, window_km: float = WINDOW_KM,
             straight_km: float = STRAIGHT_KM, min_points: int = MIN_POINTS) -> dict:
    """Сторона изгиба русла для точки.

    Возвращает словарь: `bow_side` (concave | convex | straight; None — не измерено),
    `radius_km`, `nearest_km` (расстояние от точки до оси русла), `nearest_point_km`,
    `window_km`, `reason` (если не измерено).
    """
    pts, cum = _prepare(polyline_km)
    p = np.asarray(point_km, dtype=float)
    s0, q, dist = _nearest(pts, cum, p)
    total = float(cum[-1])
    lo, hi = max(0.0, s0 - window_km), min(total, s0 + window_km)
    inside = pts[(cum > lo) & (cum < hi)]
    window_pts = np.vstack([_at(pts, cum, lo), inside, _at(pts, cum, hi)])
    base = {"nearest_km": round(dist, 3),
            "nearest_point_km": [round(float(q[0]), 3), round(float(q[1]), 3)],
            "window_km": window_km}
    if len(window_pts) < min_points:
        return {"bow_side": None, "radius_km": None, **base,
                "reason": f"в окне ±{window_km:g} км {len(window_pts)} точек < {min_points}"}
    center, radius = _fit_circle(window_pts)
    if center is None or radius is None or radius > straight_km:
        return {"bow_side": "straight",
                "radius_km": None if radius is None else round(radius, 3), **base}
    # знак: касательная в ближайшей точке (по хорде малого участка окна вокруг s0)
    eps = min(0.25, window_km / 2.0, max((hi - lo) / 2.0, 1e-6))
    tvec = _at(pts, cum, min(hi, s0 + eps)) - _at(pts, cum, max(lo, s0 - eps))
    cvec = center - q
    pvec = p - q
    cross_t_c = float(tvec[0] * cvec[1] - tvec[1] * cvec[0])
    cross_t_p = float(tvec[0] * pvec[1] - tvec[1] * pvec[0])
    if abs(cross_t_c) < 1e-12:
        return {"bow_side": "straight", "radius_km": round(radius, 3), **base}
    if abs(cross_t_p) < 1e-12:
        return {"bow_side": None, "radius_km": round(radius, 3), **base,
                "reason": "точка лежит на оси русла"}
    side = "concave" if cross_t_c * cross_t_p > 0.0 else "convex"
    return {"bow_side": side, "radius_km": round(radius, 3), **base}
