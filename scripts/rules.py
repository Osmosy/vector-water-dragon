#!/usr/bin/env python3
"""Правила трактата как измеримые признаки по маске воды (вторая ступень после силуэта).

Силуэт (IoU, chamfer) отвечает на вопрос «похожа ли вода на шаблон», но не отличает форму
от фона. Трактат судит по поведению воды вокруг 穴. Здесь — та часть правил, которую можно
измерить по одной маске воды:

- 朝抱 / 水城要圓抱 — угловой охват: сколько градусов из 360 вокруг 穴 занято водой в полосе
  радиусов 0.5–3 км (хорошо: больше 180°);
- направление водного сектора и его ширина — куда вода обращена (вода «обнимает» с этой стороны);
- 似穴 / 反弓 — точка на выпуклом мысу (мыс, где поток делится надвое, 分水) даёт малый охват:
  вода только впереди, сзади суша.

Не измеряется по маске и требует направления течения (из `water.geojson` пакета):
來要之玄 (извилистость притока), 去要回頭 (угол возврата стока), 斜飛 (резкий уход стока).
Для них поля равны null с причиной — «нет данных», а не ноль (соглашение репозитория).

Запуск:

    python scripts/rules.py --mask <water_mask.tif> --at 59.950,30.317
    python scripts/rules.py --mask <water_mask.tif> --at 51.1694,71.4491 --find-xue --search-km 2.5
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def read_mask(path: Path):
    import rasterio

    with rasterio.open(path) as ds:
        arr = ds.read(1)
        transform = tuple(ds.transform)[:6]
        crs = ds.crs
    limit = 127 if arr.max() > 1 else 0
    water = arr > limit
    return water, abs(transform[0]), transform, crs


def lonlat_to_px(transform, crs, lon: float, lat: float) -> tuple[float, float]:
    import rasterio.warp
    from rasterio.crs import CRS

    xs, ys = rasterio.warp.transform(CRS.from_epsg(4326), crs, [lon], [lat])
    a, b, c, d, e, f = transform
    det = a * e - b * d
    dx, dy = xs[0] - c, ys[0] - f
    return (e * dx - b * dy) / det, (-d * dx + a * dy) / det


def px_to_lonlat(transform, crs, col: float, row: float) -> tuple[float, float]:
    import rasterio.warp
    from rasterio.crs import CRS

    a, b, c, d, e, f = transform
    x = a * col + b * row + c
    y = d * col + e * row + f
    lon, lat = rasterio.warp.transform(crs, CRS.from_epsg(4326), [x], [y])
    return lon[0], lat[0]


def coverage_profile(water: np.ndarray, pixel_m: float, px: float, py: float,
                     band_km: tuple[float, float], step_deg: float = 5.0) -> dict:
    """Угловой охват водой вокруг точки: доля направлений, где луч в полосе встречает воду."""
    r0, r1 = band_km[0] * 1000.0 / pixel_m, band_km[1] * 1000.0 / pixel_m
    step_px = max(1.0, 30.0 / pixel_m)
    radii = np.arange(r0, r1 + step_px, step_px)
    angles = np.arange(0.0, 360.0, step_deg)
    rad = np.deg2rad(angles)
    xs = np.rint(px + np.outer(np.cos(rad), radii)).astype(int)     # (A, R)
    ys = np.rint(py + np.outer(np.sin(rad), radii)).astype(int)
    h, w = water.shape
    valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    hit = (water[np.clip(ys, 0, h - 1), np.clip(xs, 0, w - 1)] & valid).any(axis=1)
    n = len(angles)
    coverage = 360.0 * float(hit.mean()) if n else 0.0
    hit_idx = np.nonzero(hit)[0]

    if len(hit_idx) == 0:
        return {"coverage_deg": 0.0, "span_deg": 0.0, "bearing_deg": None,
                "hit_count": 0, "directions": n}
    flags = hit
    best_len, best_start = 0, 0
    for start in range(n):
        if not flags[start]:
            continue
        length = 0
        while length < n and flags[(start + length) % n]:
            length += 1
        if length > best_len:
            best_len, best_start = length, start
    span = best_len * step_deg
    centre = float(angles[(best_start + best_len // 2) % n]) % 360.0
    return {"coverage_deg": round(coverage, 1), "span_deg": round(float(span), 1),
            "bearing_deg": round(centre, 1), "hit_count": int(len(hit_idx)),
            "directions": n}


def enclosed_land(water: np.ndarray) -> np.ndarray:
    """Суша, не связанная с рамкой окна (то же определение, что `site_islands` протокола)."""
    land = ~water
    border = np.zeros_like(land)
    border[0, :] = border[-1, :] = True
    border[:, 0] = border[:, -1] = True
    reach = land & border
    while True:
        grow = np.zeros_like(reach)
        grow[1:, :] |= reach[:-1, :]
        grow[:-1, :] |= reach[1:, :]
        grow[:, 1:] |= reach[:, :-1]
        grow[:, :-1] |= reach[:, 1:]
        grow = (grow & land) | reach
        if np.array_equal(grow, reach):
            break
        reach = grow
    inside = land & ~reach
    return inside


def find_xue(water: np.ndarray, pixel_m: float, transform, crs,
             near: tuple[float, float], search_km: float = 2.5,
             band_km: tuple[float, float] = (0.5, 3.0)) -> dict:
    """Точка внутри замкнутой петли (суша, обнятая водой) с наибольшим охватом.

    Кандидаты — суша, не связанная с рамкой окна; шаг перебора — 2 пикселя.
    """
    inside = enclosed_land(water)
    h, w = water.shape
    cx, cy = near
    r_px = search_km * 1000.0 / pixel_m

    def _in_radius(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ys, xs = np.nonzero(mask)
        keep = (xs - cx) ** 2 + (ys - cy) ** 2 <= r_px ** 2
        return ys[keep], xs[keep]

    ys, xs = _in_radius(inside)
    source = "замкнутая суша"
    if len(xs) == 0:
        ys, xs = _in_radius(~water)
        source = "суша (замкнутой суши рядом нет — меандр)"
    if len(xs) == 0:
        return {"error": "в радиусе поиска нет суши"}
    best = None
    step = max(1, int(round(len(xs) / 4000)))      # не больше ~4000 кандидатов
    for i in range(0, len(xs), step):
        px, py = float(xs[i]), float(ys[i])
        prof = coverage_profile(water, pixel_m, px, py, band_km)
        score = (prof["coverage_deg"], -math.hypot(px - cx, py - cy))
        if best is None or score > best[0]:
            best = (score, px, py, prof)
    (cov, _), px, py, prof = best
    lon, lat = px_to_lonlat(transform, crs, px, py)
    return {"lat": round(lat, 5), "lon": round(lon, 5), "coverage_deg": prof["coverage_deg"],
            "bearing_deg": prof["bearing_deg"], "span_deg": prof["span_deg"],
            "px": [round(px, 1), round(py, 1)], "candidates": int(len(xs)),
            "source": source, "step_px": step}


def rules(water: np.ndarray, pixel_m: float, transform, crs, at: tuple[float, float],
          band_km: tuple[float, float] = (0.5, 3.0)) -> dict:
    lon, lat = at[1], at[0]
    px, py = lonlat_to_px(transform, crs, lon, lat)
    h, w = water.shape
    if not (0 <= int(px) < w and 0 <= int(py) < h):
        raise SystemExit(f"точка {lat},{lon} вне маски")
    prof = coverage_profile(water, pixel_m, px, py, band_km)
    # вода в точке? 穴 на суше — это правило каталога, здесь только фиксируем факт
    wet = bool(water[int(py), int(px)])
    return {
        "at": {"lat": lat, "lon": lon},
        "band_km": list(band_km),
        "xue_on_water": wet,
        "coverage_deg": prof["coverage_deg"],
        "water_span_deg": prof["span_deg"],
        "water_bearing_deg": prof["bearing_deg"],
        "rule_chaobao": ("ok" if prof["coverage_deg"] >= 180.0 else
                         "мало: вода обнимает меньше половины круга"),
        "rule_fangong": None,
        "rule_fangong_note": "反弓 (穴 на выпуклой стороне изгиба) — по маске не отличить выпуклый "
                             "мыс от острова с малой водой; нужна разметка/взгляд специалиста",
        "inflow_sinuosity": None,
        "inflow_sinuosity_note": "нужно направление течения (water.geojson пакета)",
        "outflow_return_deg": None,
        "outflow_return_deg_note": "нужно направление течения (water.geojson пакета)",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--at", required=True, help="lat,lon — точка 穴")
    ap.add_argument("--band", default="0.5,3.0", help="полоса радиусов, км: r0,r1")
    ap.add_argument("--find-xue", action="store_true",
                    help="искать внутри замкнутой петли точку с наибольшим охватом")
    ap.add_argument("--search-km", type=float, default=2.5)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    lat, lon = (float(v) for v in args.at.split(","))
    band = tuple(float(v) for v in args.band.split(","))
    water, pixel_m, transform, crs = read_mask(Path(args.mask))
    out = rules(water, pixel_m, transform, crs, (lat, lon), band)
    if args.find_xue:
        px, py = lonlat_to_px(transform, crs, lon, lat)
        out["find_xue"] = find_xue(water, pixel_m, transform, crs, (px, py),
                                   args.search_km, band)
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))
    else:
        print(f"маска: {args.mask}")
        print(f"точка: {lat}, {lon} · полоса {band[0]}–{band[1]} км")
        print(f"охват водой: {out['coverage_deg']}° (водный сектор {out['water_span_deg']}°, "
              f"направление {out['water_bearing_deg']}°); {out['rule_chaobao']}")
        if out.get("find_xue"):
            fx = out["find_xue"]
            if "error" in fx:
                print("поиск 穴:", fx["error"])
            else:
                print(f"лучшая точка внутри петли: {fx['lat']}, {fx['lon']} · "
                      f"охват {fx['coverage_deg']}° (из {fx['candidates']} кандидатов)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
