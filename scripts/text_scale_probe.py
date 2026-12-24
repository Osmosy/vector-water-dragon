#!/usr/bin/env python3
"""Проба текстового масштаба 湖蕩聚砂 (T-001, T-004): окно из шага песков, мера — внутри оболочки.

    python scripts/text_scale_probe.py --mask masks/xihu-r5-c10/water_mask.tif \
        --at 30.24124,120.14048 --title "Сиху — 小瀛洲" \
        --background-mask masks/taihu-r10-c10/water_mask.tif ...

Устройство (правки по замечанию 24.12):

1. `rules.scale_text_km` — шаг между соседними песками (半里–里 ≈ 0,3–0,6 км), не размер формы.
   Размер шаблона = шаг / медианный шаг между островами рисунка (`template_island_spacing`),
   окно = max(шаг) × factor / шаг островов. T-004 — 6,0 км, T-001 — 3,4 км.
2. IoU и chamfer считаются только внутри выпуклой оболочки шаблона +7 % (`overlay.hull_mask`):
   за краем рисунка трактат ничего не говорит, это «неизвестно», а не суша.
3. Фон — окна той же величины из своей маски и из `--background-mask` (соседние озёра),
   ближе `--exclude-km` к участку исключены.
"""

from __future__ import annotations

import argparse
import json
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


def probe(mask_path: Path, lat: float, lon: float, templates: list[str], *,
          background_masks: list[Path] | None = None, factor: float = 1.4,
          exclude_km: float = 1.5, n_background: int = 60, seed: int = 7,
          grid_max: int = 320, pad: float = 0.07) -> dict:
    water, pixel_m, transform, crs = ev.read_water(mask_path)
    px = ev.lonlat_to_pixel(transform, crs, lon, lat)
    bgs = [ev.read_water(path) for path in (background_masks or [])]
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
        target = ev.window_around(water, pixel_m, window_km, grid, px)
        if target is None:
            raise SystemExit(f"окно {window_km} км не помещается в маску {mask_path}")
        measured = ev.scale_is_measured(window_km, grid, pixel_m)
        water_t = overlay.load_mask(tpl.mask_path, grid)
        within_t = overlay.hull_mask(water_t, pad=pad)
        fit = overlay.fit(water_t, target, xue=tpl.xue, scales=(scale,), refine=True,
                          within=within_t)
        tiles = ev.background_tiles(water, pixel_m, window_km, grid, [(px, exclude_km)],
                                    rng, n_background)
        for bg_water, bg_px, _, _ in bgs:
            if len(tiles) >= n_background:
                break
            tiles += ev.background_tiles(bg_water, bg_px, window_km, grid, [], rng,
                                         n_background - len(tiles))
        bg_iou: list[float] = []
        bg_ch: list[float] = []
        for tile in tiles:
            fit_bg = overlay.fit(water_t, tile, xue=tpl.xue, scales=(scale,), refine=False,
                                 within=within_t)
            bg_iou.append(fit_bg.iou)
            bg_ch.append(fit_bg.chamfer_px)
        row: dict = {
            "template": name, "window_km": window_km, "island_spacing": round(spacing, 4),
            "grid": grid, "pixel_m": float(pixel_m), "measured": measured, "scale": scale,
            "hull_share": round(float(within_t.mean()), 3),
            "water_share": round(float(target.mean()), 3),
            "iou": round(fit.iou, 3), "chamfer_px": round(fit.chamfer_px, 1),
            "chamfer_km": round(fit.chamfer_px * window_km / grid, 2),
            "rotate_deg": fit.rotate_deg,
            "bg_n": len(bg_iou), "bg_from": 1 + len(bgs),
            "bg_iou_median": round(float(np.median(bg_iou)), 3) if bg_iou else None,
            "bg_iou_p95": round(float(np.percentile(bg_iou, 95)), 3) if bg_iou else None,
            "pct_iou": (round(ev.worse_share(bg_iou, fit.iou, lower_is_better=False))
                        if bg_iou else None),
            "pct_chamfer": (round(ev.worse_share(bg_ch, fit.chamfer_px, lower_is_better=True))
                            if bg_ch else None),
        }
        isl_t = ev.template_islands(tpl, grid)
        isl_within = overlay.hull_mask(isl_t, pad=pad)
        isl_s = ev.site_islands(target)
        stats = ev.island_stats(isl_s, window_km / grid)
        row["islands_iou"] = (
            round(overlay.fit(isl_t, isl_s, xue=tpl.xue, scales=(scale,), refine=True,
                              within=isl_within).iou, 3)
            if isl_t.any() and isl_s.any() else None)
        bg_isl: list[float] = []
        for tile in tiles:
            site_isl = ev.site_islands(tile)
            if not site_isl.any():
                continue
            bg_isl.append(overlay.fit(isl_t, site_isl, xue=tpl.xue, scales=(scale,),
                                      refine=False, within=isl_within).iou)
        row["islands_bg_n"] = len(bg_isl)
        row["islands_bg_median"] = round(float(np.median(bg_isl)), 3) if bg_isl else None
        row["islands_pct"] = (
            round(ev.worse_share(bg_isl, row["islands_iou"], lower_is_better=False))
            if bg_isl and row["islands_iou"] is not None else None)
        row["islands_site"] = len(stats)
        row["island_areas_km2"] = [s["km2"] for s in stats[:6]]
        rows.append(row)
    return {"mask": str(mask_path), "lat": lat, "lon": lon, "pixel_m": float(pixel_m),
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
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--grid-max", type=int, default=320)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    lat, lon = parse_point(args.at)
    result = probe(Path(args.mask), lat, lon,
                   [name.strip() for name in args.templates.split(",") if name.strip()],
                   background_masks=[Path(p) for p in args.background_mask],
                   factor=args.factor, exclude_km=args.exclude_km,
                   n_background=args.n_background, seed=args.seed, grid_max=args.grid_max)
    print(f"{args.title or args.mask}: {lat:.5f}, {lon:.5f}; пиксель {result['pixel_m']:g} м")
    for row in result["rows"]:
        print(f"  {row['template']}: окно {row['window_km']:g} км (шаг островов "
              f"{row['island_spacing']}, масштаб {row['scale']}), сетка {row['grid']}², "
              f"вода в окне {row['water_share']:.3f}, измерено: {row['measured']}")
        print(f"      вода: IoU {row['iou']}, chamfer {row['chamfer_px']} px "
              f"({row['chamfer_km']} км), поворот {row['rotate_deg']}°; фон n={row['bg_n']}, "
              f"медиана {row['bg_iou_median']}, p95 {row['bg_iou_p95']} → перцентиль IoU "
              f"{row['pct_iou']} %, chamfer {row['pct_chamfer']} %")
        areas = ", ".join(f"{a:g}" for a in row["island_areas_km2"]) or "—"
        print(f"      острова: IoU {row['islands_iou']} (в окне {row['islands_site']}: {areas} км²); "
              f"фон n={row['islands_bg_n']}, медиана {row['islands_bg_median']} → перцентиль "
              f"{row['islands_pct']} %")
    if args.json:
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
        print(f"json: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
