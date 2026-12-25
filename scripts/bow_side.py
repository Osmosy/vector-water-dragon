#!/usr/bin/env python3
"""Сторона изгиба русла (反弓) для точки: `bow_side` по осевой линии OSM.

Объявлено до прогона (docs/evaluation.md, 24.12.2026): осевая линия русла в пределах
±1,5 км по дуге от ближайшей к точке позиции русла; по точкам окна (≥ 5) — окружность
наименьших квадратов, R = 1/|κ|; R > 5,0 км → `straight`; иначе `concave` (центр кривизны
с той же стороны русла, что и точка — вогнутый берег) или `convex` (с противоположной —
выпуклый берег, 反弓水).

    python scripts/bow_side.py --at "Москва-Сити:55.749,37.537" \\
        --at "Стрелка НН:56.334,43.972" --at "Петербург:59.950,30.317" \\
        --at "Астана:51.1694,71.4491" --sector "Стрелка НН:masks/strelka-r5-c10/water_mask.tif" \\
        --json /tmp/bow.json

Осевая линия — `waterway=river|canal` из OpenStreetMap (Overpass, ODbL): ближайший к точке
way, склеенный с соседями по общим узлам до длины ±1,5 км по дуге. «Спокойная широкая вода
перед точкой» (справочно) — доля пикселей воды в секторе ±45° вокруг направления на
ближайшую точку русла, кольцо 0,3–1,5 км, по маске `geosite silhouette` (10 м).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from waterdragon.bow import STRAIGHT_KM, WINDOW_KM, bow_side  # noqa: E402

MIRRORS = (
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://overpass.osm.ch/api/interpreter",
)
USER_AGENT = "vector-water-dragon/0.1 (bow_side; https://github.com/Osmosy/vector-water-dragon)"
KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON = 111.320


def _project(lat0: float, lon0: float, pts: list[tuple[float, float]]) -> np.ndarray:
    """(lat, lon) → км в локальной проекции относительно (lat0, lon0)."""
    kx = KM_PER_DEG_LON * max(0.05, math.cos(math.radians(lat0)))
    return np.array([[(lon - lon0) * kx, (lat - lat0) * KM_PER_DEG_LAT] for lat, lon in pts],
                    dtype=float)


def parse_point(text: str) -> tuple[str, float, float]:
    if ":" in text:
        name, coords = text.split(":", 1)
    else:
        name, coords = text, text
    lat, lon = (float(v) for v in coords.split(","))
    return name.strip(), lat, lon


def fetch_river_ways(lat: float, lon: float, radius_m: float = 3000.0,
                     timeout: int = 60) -> tuple[list[dict], str]:
    """Ways `waterway=river|canal` вокруг точки с геометрией; возвращает (ways, зеркало)."""
    query = ("[out:json][timeout:60];"
             f'way["waterway"~"^(river|canal)$"](around:{radius_m:.0f},{lat},{lon});'
             "out body geom;")
    last_error: Exception | None = None
    for mirror in MIRRORS:
        try:
            req = urllib.request.Request(mirror, data=query.encode("utf-8"), headers={
                "User-Agent": USER_AGENT, "Content-Type": "application/x-www-form-urlencoded"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            ways = [e for e in data.get("elements", [])
                    if e.get("type") == "way" and e.get("geometry")]
            return ways, mirror
        except Exception as exc:  # noqa: BLE001 - перебираем зеркала
            last_error = exc
    raise RuntimeError(f"Overpass недоступен: {last_error}")


def _way_points(way: dict) -> list[tuple[float, float]]:
    return [(float(g["lat"]), float(g["lon"])) for g in way["geometry"]]


def _end_key(way: dict, end: bool):
    """Ключ конца way: id узла OSM, иначе округлённые координаты."""
    nodes = way.get("nodes") or []
    if nodes:
        return ("node", nodes[-1] if end else nodes[0])
    geom = way["geometry"]
    g = geom[-1] if end else geom[0]
    return ("pt", round(float(g["lat"]), 5), round(float(g["lon"]), 5))


def _nearest_way(ways: list[dict], lat0: float, lon0: float) -> tuple[int, float]:
    best_i, best_d = -1, float("inf")
    p = np.zeros(2)
    for i, way in enumerate(ways):
        pts = _project(lat0, lon0, _way_points(way))
        if len(pts) < 2:
            continue
        for a, b in zip(pts[:-1], pts[1:]):
            ab = b - a
            denom = float(ab @ ab)
            t = 0.0 if denom <= 1e-18 else float(np.clip(((-a) @ ab) / denom, 0.0, 1.0))
            q = a + ab * t
            d = float(np.hypot(*(q - p)))
            if d < best_d:
                best_d, best_i = d, i
    return best_i, best_d


def _oriented_keys(way: dict, rev: bool) -> tuple[tuple, tuple]:
    """Ключи начала и конца way с учётом разворота (id узла, иначе округлённые координаты)."""
    start = _end_key(way, end=rev)
    end = _end_key(way, end=not rev)
    return start, end


def _oriented_points(way: dict, rev: bool) -> list[tuple[float, float]]:
    pts = _way_points(way)
    return list(reversed(pts)) if rev else pts


def _chain_points(ways: list[dict], chosen: int, lat0: float, lon0: float,
                  need_km: float = WINDOW_KM + 0.5) -> tuple[list[int], list[tuple[float, float]]]:
    """Склеенная осевая линия вокруг выбранного way: (id way по порядку, точки lat/lon).

    Тянуть с каждого конца, пока от ближайшей к точке позиции русла до конца цепочки
    не станет `need_km` = ±окно + запас (иначе окно ±1,5 км обрезано концом цепочки).
    """
    from waterdragon.bow import _nearest

    entries: list[tuple[int, bool]] = [(chosen, False)]

    def direction(a: tuple[float, float], b: tuple[float, float]) -> np.ndarray:
        v = _project(lat0, lon0, [a, b])[1] - _project(lat0, lon0, [a, b])[0]
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-12 else v

    def all_points() -> list[tuple[float, float]]:
        return [p for idx, rev in entries for p in _oriented_points(ways[idx], rev)]

    def nearest_arc() -> tuple[float, float]:
        km = _project(lat0, lon0, all_points())
        if len(km) < 2:
            return 0.0, 0.0
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(km, axis=0).T))])
        s0, _, _ = _nearest(km, cum, np.zeros(2))
        return float(s0), float(cum[-1])

    def extend(at_end: bool) -> None:
        nonlocal entries
        while True:
            s0, total = nearest_arc()
            if at_end and total - s0 >= need_km:
                return
            if not at_end and s0 >= need_km:
                return
            idx, rev = entries[-1] if at_end else entries[0]
            way = ways[idx]
            pts = _oriented_points(way, rev)
            key = _oriented_keys(way, rev)[1] if at_end else _oriented_keys(way, rev)[0]
            cur_dir = (direction(pts[-2], pts[-1]) if at_end and len(pts) >= 2
                       else direction(pts[1], pts[0]) if not at_end and len(pts) >= 2 else None)
            used = {i for i, _ in entries}
            best: tuple[float, int, bool] | None = None
            for j, other in enumerate(ways):
                if j in used:
                    continue
                s_key, e_key = _oriented_keys(other, False)
                if at_end:
                    cand_rev = False if s_key == key else (True if e_key == key else None)
                else:
                    cand_rev = False if e_key == key else (True if s_key == key else None)
                if cand_rev is None:
                    continue
                cp = _oriented_points(other, cand_rev)
                cand_dir = (direction(cp[0], cp[1]) if at_end and len(cp) >= 2
                            else direction(cp[-2], cp[-1]) if not at_end and len(cp) >= 2 else None)
                score = float(cur_dir @ cand_dir) if (cur_dir is not None and cand_dir is not None) else -2.0
                if best is None or score > best[0]:
                    best = (score, j, cand_rev)
            if best is None:
                return
            _, j, cand_rev = best
            entries = entries + [(j, cand_rev)] if at_end else [(j, cand_rev)] + entries

    extend(True)
    extend(False)
    out: list[tuple[float, float]] = []
    for idx, rev in entries:
        for p in _oriented_points(ways[idx], rev):
            if not out or (abs(p[0] - out[-1][0]) > 1e-9 or abs(p[1] - out[-1][1]) > 1e-9):
                out.append(p)
    return [idx for idx, _ in entries], out


def water_share_in_sector(mask_path: Path, lat: float, lon: float,
                          toward_lat: float, toward_lon: float,
                          *, sector_deg: float = 45.0, ring_km: tuple[float, float] = (0.3, 1.5)) -> dict:
    """Доля воды в секторе ±sector_deg° перед точкой (направление на ближайшее русло)."""
    import rasterio

    import evaluate as ev  # noqa: E402 — scripts/evaluate.py

    water, pixel_m, transform, crs = ev.read_water(mask_path)
    conv = ev.lonlat_to_pixel
    px, py = conv(transform, crs, lon, lat)
    qx, qy = conv(transform, crs, toward_lon, toward_lat)
    # направление «вперёд» в пиксельных координатах (ось x — вправо, y — вниз)
    fx, fy = qx - px, qy - py
    nf = math.hypot(fx, fy)
    if nf < 1e-9:
        return {"share": None, "reason": "направление на русло не определено"}
    fx, fy = fx / nf, fy / nf
    h, w = water.shape
    side = int(round(ring_km[1] * 1000.0 / pixel_m)) + 2
    y0, y1 = max(0, int(py) - side), min(h, int(py) + side + 1)
    x0, x1 = max(0, int(px) - side), min(w, int(px) + side + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx, dy = xx - px, yy - py
    rr = np.hypot(dx, dy) * pixel_m / 1000.0
    ring = (rr >= ring_km[0]) & (rr <= ring_km[1])
    dot = dx * fx + dy * fy
    cross = dx * fy - dy * fx
    ang = np.degrees(np.arctan2(np.abs(cross), dot))
    sector = ring & (dot > 0) & (ang <= sector_deg)
    if not sector.any():
        return {"share": None, "reason": "сектор вне маски"}
    win = water[y0:y1, x0:x1]
    return {"share": round(float(win[sector].mean()), 3),
            "pixels": int(sector.sum()),
            "ring_km": list(ring_km), "sector_deg": sector_deg}


def measure_point(name: str, lat: float, lon: float, *, sector_mask: Path | None = None) -> dict:
    ways, mirror = fetch_river_ways(lat, lon)
    if not ways:
        return {"name": name, "lat": lat, "lon": lon, "bow_side": None,
                "reason": "в радиусе 3 км нет waterway=river|canal"}
    idx, dist_km = _nearest_way(ways, lat, lon)
    if idx < 0:
        return {"name": name, "lat": lat, "lon": lon, "bow_side": None,
                "reason": "нет пригодной геометрии русла"}
    order, chain = _chain_points(ways, idx, lat, lon)
    poly = _project(lat, lon, chain)
    res = bow_side(poly, (0.0, 0.0))
    chosen = ways[idx]
    out = {
        "name": name, "lat": lat, "lon": lon,
        "bow_side": res["bow_side"], "radius_km": res["radius_km"],
        "nearest_m": round(res["nearest_km"] * 1000.0, 1),
        "river": (chosen.get("tags") or {}).get("name"),
        "way_ids": [ways[i].get("id") for i in order],
        "chain_km": round(float(np.sum(np.hypot(*np.diff(poly, axis=0).T))), 2),
        "source": "OSM Overpass, waterway=river|canal",
        "mirror": mirror,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "thresholds": {"window_km": WINDOW_KM, "straight_km": STRAIGHT_KM},
    }
    if res.get("reason"):
        out["reason"] = res["reason"]
    if sector_mask is not None:
        # ближайшая точка русла в градусах (локальная проекция → lat/lon)
        kx = KM_PER_DEG_LON * max(0.05, math.cos(math.radians(lat)))
        q = res["nearest_point_km"]
        qlat = lat + q[1] / KM_PER_DEG_LAT
        qlon = lon + q[0] / kx
        sect = water_share_in_sector(Path(sector_mask), lat, lon, qlat, qlon)
        out["water_sector"] = sect
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--at", action="append", default=[],
                    help="имя:lat,lon (можно несколько)")
    ap.add_argument("--sector", action="append", default=[],
                    help="имя:путь к water_mask.tif — посчитать долю воды перед точкой")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    sectors = {}
    for spec in args.sector:
        nm, path = spec.split(":", 1)
        sectors[nm.strip()] = Path(path.strip())
    rows = []
    for spec in args.at:
        name, lat, lon = parse_point(spec)
        row = measure_point(name, lat, lon, sector_mask=sectors.get(name))
        rows.append(row)
        share = (row.get("water_sector") or {}).get("share")
        print(f"{name}: {lat}, {lon} → bow_side={row.get('bow_side')}, R={row.get('radius_km')} км, "
              f"до русла {row.get('nearest_m')} м, река {row.get('river')}"
              + (f", вода в секторе {share}" if share is not None else ""))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
        print(f"json: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
