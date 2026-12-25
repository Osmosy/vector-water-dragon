#!/usr/bin/env python3
"""Проба текстового масштаба 湖蕩聚砂 (T-001, T-004): два режима — свободный поиск и закреплённая 穴.

    python scripts/text_scale_probe.py --mask masks/xihu-r5-c10/water_mask.tif \
        --at 30.24124,120.14048 --title "Сиху — 小瀛洲" \
        --background-mask masks/qiandao-r10-c10/water_mask.tif ...

Устройство (правки 24.12):

1. `rules.scale_text_km` — шаг между соседними песками (半里–里 ≈ 0,3–0,6 км), не размер формы.
   Окно = max(шаг) × factor / шаг островов (`window_km_small_for`): T-004 6,0 км, T-001 3,4 км.
2. IoU и chamfer — только внутри выпуклой оболочки шаблона +7 % (`overlay.hull_mask`).
3. Два режима в каждой строке:
   - `free` — свободный поиск (`anchor_xue=False`): шаблон сам ставит 穴; пишем, куда она
     попала (`xue_px`, `xue_lat`, `xue_lon`) и расстояние до ближайшего острова окна, км;
   - `anchored` — 穴 закреплена в центре окна (`anchor_xue=True`, точка участка = центр окна);
     фон — окна, центр которых случайный остров (`island_tiles`: сравнивается «остров участка
     против случайного острова»), для воды и островов.
4. Фон — окна той же величины из своей маски и `--background-mask` (соседние озёра); для
   островов — только окна, где острова есть; нужно не меньше 60 окон (см. `bg_n`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import evaluate as ev  # noqa: E402
from waterdragon import catalog, overlay  # noqa: E402


def parse_point(text: str) -> tuple[float, float]:
    lat, lon = text.split(",")
    return float(lat), float(lon)


def _xue_to_lonlat(xue_xy: tuple[float, float], lat: float, lon: float, window_km: float,
                   grid: int) -> tuple[float, float]:
    """Пиксель окна → градусы (линейно от центра окна; хватает для расстояния до острова)."""
    km_per_px = window_km / grid
    dx_m = (xue_xy[0] - grid / 2.0) * km_per_px * 1000.0
    dy_m = (grid / 2.0 - xue_xy[1]) * km_per_px * 1000.0
    return (lat + dy_m / 111320.0,
            lon + dx_m / (111320.0 * max(0.05, math.cos(math.radians(lat)))))


def _nearest_island_km(isl: np.ndarray, xue_xy: tuple[float, float],
                       km_per_px: float) -> float | None:
    ys, xs = np.nonzero(isl)
    if xs.size == 0:
        return None
    d = float(np.hypot(xs - xue_xy[0], ys - xue_xy[1]).min())
    return round(d * km_per_px, 2)


def _on_island(isl: np.ndarray, xue_xy: tuple[float, float]) -> bool:
    x, y = int(round(xue_xy[0])), int(round(xue_xy[1]))
    return 0 <= y < isl.shape[0] and 0 <= x < isl.shape[1] and bool(isl[y, x])


def _mode_stats(fit, bg_iou: list[float], bg_ch: list[float]) -> dict:
    return {
        "iou": round(fit.iou, 3), "chamfer_px": round(fit.chamfer_px, 1),
        "rotate_deg": fit.rotate_deg,
        "bg_n": len(bg_iou),
        "bg_iou_median": round(float(np.median(bg_iou)), 3) if bg_iou else None,
        "bg_iou_p95": round(float(np.percentile(bg_iou, 95)), 3) if bg_iou else None,
        "pct_iou": (round(ev.worse_share(bg_iou, fit.iou, lower_is_better=False))
                    if bg_iou else None),
        "pct_chamfer": (round(ev.worse_share(bg_ch, fit.chamfer_px, lower_is_better=True))
                        if bg_ch else None),
    }


def _islands_stats(iou: float | None, bg: list[float]) -> dict:
    return {
        "iou": iou,
        "bg_n": len(bg),
        "bg_median": round(float(np.median(bg)), 3) if bg else None,
        "pct": (round(ev.worse_share(bg, iou, lower_is_better=False))
                if bg and iou is not None else None),
    }


def probe(mask_path: Path, lat: float, lon: float, templates: list[str], *,
          background_masks: list[Path] | None = None, factor: float = 1.4,
          exclude_km: float = 1.5, n_background: int = 60, n_island_background: int = 60,
          pool_limit: int = 250, seed: int = 7, grid_max: int = 320, pad: float = 0.07,
          own_background: bool = True) -> dict:
    water, pixel_m, transform, crs = ev.read_water(mask_path)
    px = ev.lonlat_to_pixel(transform, crs, lon, lat)
    px, xue_shift_m = ev.snap_to_island(water, pixel_m, px)
    bgs = []
    for path in (background_masks or []):
        bg_water, bg_pixel_m, bg_transform, bg_crs = ev.read_water(path)
        bgs.append((bg_water, bg_pixel_m,
                    ev.lonlat_to_pixel(bg_transform, bg_crs, lon, lat)))
    rng = np.random.default_rng(seed)
    rows = []
    for name in templates:
        tpl = catalog.load(name)
        window_km = ev.window_km_small_for(tpl, factor)
        spacing = ev.template_island_spacing(tpl)
        scale = ev.text_scale_for(tpl, window_km)
        if window_km is None or spacing is None or scale is None:
            continue
        grid = max(ev.MIN_NATIVE_PX, min(grid_max, int(round(window_km * 1000.0 / pixel_m))))
        km_per_px = window_km / grid
        target = ev.window_around(water, pixel_m, window_km, grid, px)
        if target is None:
            raise SystemExit(f"окно {window_km} км не помещается в маску {mask_path}")
        measured = ev.scale_is_measured(window_km, grid, pixel_m)
        water_t = overlay.load_mask(tpl.mask_path, grid)
        within_t = overlay.hull_mask(water_t, pad=pad)
        isl_t = ev.template_islands(tpl, grid)
        isl_within = overlay.hull_mask(isl_t, pad=pad)
        isl_s = ev.site_islands(target)
        stats = ev.island_stats(isl_s, km_per_px)

        # фон: своя маска (кроме района участка) + соседние озёра; окна не перекрываются
        pool: list[np.ndarray] = []
        if own_background:
            pool = ev.background_tiles(water, pixel_m, window_km, grid,
                                       [(px, exclude_km)], rng, pool_limit)
        for bg_water, bg_px, cand_px in bgs:
            excl = [(cand_px, exclude_km)] if exclude_km and exclude_km > 0 else []
            pool += ev.background_tiles(bg_water, bg_px, window_km, grid, excl, rng,
                                        pool_limit)
        pool = pool[:pool_limit]
        water_tiles = pool[:n_background]
        # фон anchored: центр каждого окна — случайный остров (своя маска, потом озёра);
        # у 湖蕩聚砂 穴 стоит на острове, случайный центр даёт вырожденный фон (медиана ~0)
        anchored_tiles: list[np.ndarray] = []
        if own_background:
            anchored_tiles = ev.island_tiles(
                water, pixel_m, window_km, grid, [(px, exclude_km)], rng, n_island_background)
        for bg_water, bg_px, cand_px in bgs:
            if len(anchored_tiles) >= n_island_background:
                break
            excl = [(cand_px, exclude_km)] if exclude_km and exclude_km > 0 else []
            anchored_tiles += ev.island_tiles(
                bg_water, bg_px, window_km, grid, excl, rng,
                n_island_background - len(anchored_tiles))
        anchored_tiles = anchored_tiles[:n_island_background]
        anchored_isl = [(tile, ev.site_islands(tile)) for tile in anchored_tiles]
        island_tiles: list[tuple[np.ndarray, np.ndarray]] = []
        for tile in pool:
            w_isl = ev.site_islands(tile)
            if w_isl.any():
                island_tiles.append((tile, w_isl))
            if len(island_tiles) >= n_island_background:
                break

        row: dict = {
            "template": name, "window_km": window_km,
            "island_spacing": round(spacing, 4), "grid": grid, "pixel_m": float(pixel_m),
            "measured": measured, "scale": scale, "hull_share": round(float(within_t.mean()), 3),
            "water_share": round(float(target.mean()), 3), "xue_shift_m": xue_shift_m,
            "islands_site": len(stats), "island_areas_km2": [s["km2"] for s in stats[:6]],
        }
        for mode, anchor in (("free", False), ("anchored", True)):
            w_tiles = anchored_tiles if anchor else water_tiles
            i_tiles = anchored_isl if anchor else island_tiles
            fit = overlay.fit(water_t, target, xue=tpl.xue, scales=(scale,), refine=True,
                              within=within_t, anchor_xue=anchor)
            bg_iou: list[float] = []
            bg_ch: list[float] = []
            for tile in w_tiles:
                bg_fit = overlay.fit(water_t, tile, xue=tpl.xue, scales=(scale,),
                                     refine=False, within=within_t, anchor_xue=anchor)
                bg_iou.append(bg_fit.iou)
                bg_ch.append(bg_fit.chamfer_px)
            spp = _mode_stats(fit, bg_iou, bg_ch)
            spp["chamfer_km"] = round(fit.chamfer_px * km_per_px, 2)
            spp["xue_px"] = [round(fit.xue_xy[0], 1), round(fit.xue_xy[1], 1)]
            if not anchor:
                xlat, xlon = _xue_to_lonlat(fit.xue_xy, lat, lon, window_km, grid)
                spp.update({
                    "xue_lat": round(xlat, 5), "xue_lon": round(xlon, 5),
                    "xue_offset_km": round(math.hypot(fit.xue_xy[0] - grid / 2.0,
                                                      fit.xue_xy[1] - grid / 2.0) * km_per_px, 2),
                    "xue_on_island": _on_island(isl_s, fit.xue_xy),
                    "xue_to_island_km": _nearest_island_km(isl_s, fit.xue_xy, km_per_px),
                })
            # острова: та же мера и тот же режим
            isl_iou = (overlay.fit(isl_t, isl_s, xue=tpl.xue, scales=(scale,), refine=True,
                                   within=isl_within, anchor_xue=anchor).iou
                       if isl_t.any() and isl_s.any() else None)
            bg_isl: list[float] = []
            for _tile, w_isl in i_tiles:
                bg_isl.append(overlay.fit(isl_t, w_isl, xue=tpl.xue, scales=(scale,),
                                          refine=False, within=isl_within,
                                          anchor_xue=anchor).iou)
            row[mode] = {"water": spp,
                         "islands": _islands_stats(round(isl_iou, 3) if isl_iou is not None
                                                   else None, bg_isl)}
        rows.append(row)
    return {"mask": str(mask_path), "lat": lat, "lon": lon, "pixel_m": float(pixel_m),
            "xue_shift_m": xue_shift_m,
            "background_masks": [str(p) for p in (background_masks or [])], "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description="Проба текстового масштаба 湖蕩聚砂")
    ap.add_argument("--mask", required=True, help="water_mask.tif из geosite silhouette")
    ap.add_argument("--at", required=True, help="lat,lon — точка 穴 (центр окна)")
    ap.add_argument("--title", default="")
    ap.add_argument("--templates", default="T-001,T-004")
    ap.add_argument("--background-mask", action="append", default=[],
                    help="маска соседнего озера для фона (можно несколько)")
    ap.add_argument("--factor", type=float, default=1.4)
    ap.add_argument("--exclude-km", type=float, default=1.5)
    ap.add_argument("--n-background", type=int, default=60)
    ap.add_argument("--n-island-background", type=int, default=60)
    ap.add_argument("--pool-limit", type=int, default=250)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--grid-max", type=int, default=320)
    ap.add_argument("--no-own-background", action="store_true",
                    help="фон только из --background-mask (маски других озёр), своя маска не берётся")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    lat, lon = parse_point(args.at)
    result = probe(Path(args.mask), lat, lon,
                   [name.strip() for name in args.templates.split(",") if name.strip()],
                   background_masks=[Path(p) for p in args.background_mask],
                   factor=args.factor, exclude_km=args.exclude_km,
                   n_background=args.n_background,
                   n_island_background=args.n_island_background,
                   pool_limit=args.pool_limit, seed=args.seed, grid_max=args.grid_max,
                   own_background=not args.no_own_background)
    shift = result.get("xue_shift_m")
    if shift is None:
        shift_txt = "; 穴 на воде, остров дальше 50 м — не сдвигалась"
    elif shift == 0:
        shift_txt = "; 穴 на острове"
    else:
        shift_txt = f"; 穴 сдвинута на остров на {shift:g} м"
    print(f"{args.title or args.mask}: {lat:.5f}, {lon:.5f}; пиксель {result['pixel_m']:g} м{shift_txt}")
    for row in result["rows"]:
        print(f"  {row['template']}: окно {row['window_km']:g} км (шаг островов "
              f"{row['island_spacing']}, масштаб {row['scale']}), сетка {row['grid']}², "
              f"вода в окне {row['water_share']:.3f}, островов {row['islands_site']}, "
              f"измерено: {row['measured']}")
        for mode, label in (("free", "свободный поиск"), ("anchored", "穴 закреплена")):
            w = row[mode]["water"]
            extra = ""
            if mode == "free":
                extra = (f"; 穴 шаблона ({w['xue_lat']}, {w['xue_lon']}), смещение "
                         f"{w['xue_offset_km']} км, до острова {w['xue_to_island_km']} км"
                         f"{', на острове' if w['xue_on_island'] else ''}")
            print(f"      [{label}] вода: IoU {w['iou']}, chamfer {w['chamfer_px']} px "
                  f"({w['chamfer_km']} км), поворот {w['rotate_deg']}°; фон n={w['bg_n']}, "
                  f"медиана {w['bg_iou_median']} → перцентиль IoU {w['pct_iou']} %, chamfer "
                  f"{w['pct_chamfer']} %{extra}")
            i = row[mode]["islands"]
            print(f"      [{label}] острова: IoU {i['iou']}; фон n={i['bg_n']}, "
                  f"медиана {i['bg_median']} → перцентиль {i['pct']} %")
    if args.json:
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
        print(f"json: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
