#!/usr/bin/env python3
"""Мера по устройству формы 湖蕩聚砂 (лист 21): пять чисел по островам вокруг 穴.

Слова трактата → числа (определения объявлены в docs/evaluation.md до прогона):

  四顧朝應      `sectors8`    — сколько из 8 секторов (45°, центр на востоке) занято
                                центроидами островов вокруг 穴;
  雙雙回頭顧穴  `axis_share`  — ОСНОВНАЯ МЕРА: среди вытянутых островов (e ≥ 1.5) доля
                                с главной осью к 穴 (угол ≤ 30°);
  橫砂架欄于後  `bar_behind`  — есть ли вытянутый остров поперёк оси 朝 (60–90°) позади
                                穴 (±45° от «назад», 0,3–2,0 км); ось 朝 — из поворота
                                наложения шаблона (穴 → mouth), это прокси, число справочное;
  四畔俱係湖蕩  `lake_round`  — 穴 на острове и вода в кольце 0,3–1,5 км ≥ 0,8;
  半里一里      `spacing_km`  — медиана расстояния до ближайшего соседа по центроидам
                                островов; `spacing_ok` — 0,3 ≤ медиана ≤ 0,6 км.

Окно — текстовое окно шаблона (T-001 3,4 км, T-004 6,0 км), режим anchored (穴 = центр
окна), сетка 320², маска 10 м. Острова — `evaluate.site_islands` (суша, не связанная с
рамкой, ≥ 4 px). Фон — окна вокруг случайных островов (`evaluate.island_tiles`, ≥ 60),
тот же, что у основной меры пробы 24.12.

    python scripts/shape_measure.py --mask masks/xihu-r5-c10/water_mask.tif \
        --at 30.24859,120.13966 --title "Сиху — 湖心亭" \
        --background-mask masks/qiandao-r25-c10/water_mask.tif ...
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

ELONGATION = 1.5      # вытянутый остров: √(λ1/λ2) ≥ 1.5
ALIGN_DEG = 30.0      # ось «к 穴»: угол ≤ 30°
MIN_ELONGATED = 3     # доля из двух островов (2 из 2 = 100 %) — не мера: меньше трёх — null
TRANSVERSE = (60.0, 90.0)   # ось поперёк 朝
REAR_DEG = 45.0       # задний сектор
BAR_KM = (0.3, 2.0)
RING_KM = (0.3, 1.5)
# 半里–里: 清里 ≈ 576 м (1 ли = 180 丈, 营造尺 32 см → 1 丈 = 3,2 м → 576 м; миньский ли ≈ 560 м);
# полли ≈ 0,288 км, ли ≈ 0,576 км. Прежнее «0,3–0,6 км» — округление вверх (им посчитаны окна).
SPACING_KM = (0.28, 0.58)


def parse_point(text: str) -> tuple[float, float]:
    lat, lon = text.split(",")
    return float(lat), float(lon)


def _components(mask: np.ndarray) -> list[np.ndarray]:
    """Связные компоненты (4-связность) как массивы координат [(y, x), ...]."""
    seen = np.zeros_like(mask)
    out: list[np.ndarray] = []
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        stack = [(int(y), int(x))]
        seen[y, x] = True
        blob = []
        while stack:
            cy, cx = stack.pop()
            blob.append((cy, cx))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] \
                        and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        out.append(np.asarray(blob, dtype=float))
    return out


def island_objects(islands: np.ndarray, km_per_px: float, min_px: int = 4) -> list[dict]:
    """Острова как объекты: площадь, центроид, вытянутость и ось (PCA)."""
    objs = []
    for pts in _components(islands):
        if len(pts) < min_px:
            continue
        ys, xs = pts[:, 0], pts[:, 1]
        cx, cy = float(xs.mean()), float(ys.mean())
        cov = np.cov(np.vstack([xs - cx, ys - cy]))
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)[::-1]
        l1, l2 = float(vals[order[0]]), float(max(vals[order[1]], 0.0))
        elong = math.sqrt(l1 / l2) if l2 > 1e-9 else float("inf")
        v = vecs[:, order[0]]
        axis = math.degrees(math.atan2(float(v[1]), float(v[0]))) % 180.0
        objs.append({
            "px": int(len(pts)), "km2": round(len(pts) * km_per_px ** 2, 4),
            "cx": cx, "cy": cy, "elongation": round(elong, 2) if math.isfinite(elong) else None,
            "axis_deg": round(axis, 1),
        })
    return objs


def _angle_between_line_and_dir(axis_deg: float, dir_deg: float) -> float:
    """Угол между неориентированной осью (мод 180°) и направлением, 0..90°."""
    diff = abs((axis_deg - dir_deg) % 180.0)
    return min(diff, 180.0 - diff)


def shape_numbers(islands: np.ndarray, water: np.ndarray, km_per_px: float,
                  forward_deg: float | None = None) -> dict:
    """Пять чисел листа 21 для окна; `forward_deg` — ось 朝 (направление «вперёд», экранные
    градусы: 0° — вправо, 90° — вниз); без неё `bar_behind` = None."""
    size = islands.shape[0]
    c0 = (size - 1) / 2.0
    objs = island_objects(islands, km_per_px)

    # 四顧朝應: 8 секторов по 45°, центр первого — восток (0°)
    sectors = set()
    for o in objs:
        ang = math.degrees(math.atan2(-(o["cy"] - c0), o["cx"] - c0)) % 360.0
        sectors.add(int(((ang + 22.5) % 360.0) // 45.0))

    # 雙雙回頭顧穴: вытянутые острова, ось к 穴
    elongated = [o for o in objs if o["elongation"] is not None and o["elongation"] >= ELONGATION]
    axis_measured = len(elongated) >= MIN_ELONGATED
    axis_share = None
    if axis_measured:
        aligned = 0
        for o in elongated:
            to_xue = math.degrees(math.atan2(c0 - o["cy"], c0 - o["cx"]))
            if _angle_between_line_and_dir(o["axis_deg"], to_xue) <= ALIGN_DEG:
                aligned += 1
        axis_share = round(aligned / len(elongated), 3)

    # 橫砂架欄于後: вытянутый остров поперёк 朝 позади 穴
    bar_behind = None
    if forward_deg is not None:
        f = math.radians(forward_deg)
        fx, fy = math.cos(f), math.sin(f)
        bar_behind = 0
        for o in elongated:
            vx, vy = o["cx"] - c0, o["cy"] - c0
            dist = math.hypot(vx, vy) * km_per_px
            if not (BAR_KM[0] <= dist <= BAR_KM[1]):
                continue
            behind_proj = -(vx * fx + vy * fy)          # > 0 — позади 穴
            if behind_proj <= 0:
                continue
            ang_v = math.degrees(math.atan2(vy, vx))    # экранные градусы
            rear_ang = (ang_v - (forward_deg + 180.0) + 180.0) % 360.0 - 180.0
            if abs(rear_ang) > REAR_DEG:
                continue
            cross_ang = _angle_between_line_and_dir(o["axis_deg"], forward_deg)
            if TRANSVERSE[0] <= cross_ang <= TRANSVERSE[1]:
                bar_behind = 1
                break

    # 四畔俱係湖蕩: 穴 на острове, вода в кольце
    yi, xi = int(round(c0)), int(round(c0))
    on_island = bool(islands[yi, xi])
    yy, xx = np.mgrid[0:size, 0:size]
    rr = np.hypot(xx - c0, yy - c0) * km_per_px
    ring = (rr >= RING_KM[0]) & (rr <= RING_KM[1])
    water_ring = round(float(water[ring].mean()), 3) if ring.any() else None
    lake_round = bool(on_island and water_ring is not None and water_ring >= 0.8)
    lake_round = int(lake_round)

    # 半里一里: медиана расстояния до ближайшего соседа
    spacing = None
    spacing_ok = 0
    if len(objs) >= 2:
        pts = np.array([[o["cx"], o["cy"]] for o in objs])
        d = np.hypot(pts[:, 0, None] - pts[None, :, 0], pts[:, 1, None] - pts[None, :, 1])
        np.fill_diagonal(d, np.inf)
        spacing = round(float(np.median(d.min(axis=1)) * km_per_px), 3)
        spacing_ok = int(SPACING_KM[0] <= spacing <= SPACING_KM[1])

    return {
        "islands_n": len(objs), "elongated_n": len(elongated),
        "axis_measured": axis_measured, "axis_min_elongated": MIN_ELONGATED,
        "sectors8": len(sectors), "axis_share": axis_share, "bar_behind": bar_behind,
        "lake_round": lake_round, "water_ring": water_ring, "on_island": on_island,
        "spacing_km": spacing, "spacing_ok": spacing_ok,
    }


def forward_axis(tpl: catalog.Template, grid: int, rotate_deg: float) -> float:
    """Ось 朝 (穴 → mouth) после поворота наложения; экранные градусы (y вниз)."""
    xue = tpl.xue
    mouth = None
    for node in tpl.graph.get("nodes", []):
        if node.get("kind") == "mouth":
            mouth = (float(node["x"]), float(node["y"]))
            break
    if mouth is None or xue is None:
        return 0.0
    px = (mouth[0] - xue[0]) * grid
    py = (mouth[1] - xue[1]) * grid
    theta = math.radians(rotate_deg)
    sx = math.cos(theta) * px + math.sin(theta) * py
    sy = -math.sin(theta) * px + math.cos(theta) * py
    return math.degrees(math.atan2(sy, sx)) % 360.0


def _num_stats(bg: list[float], value: float | None) -> dict:
    if value is None or not bg:
        return {"value": value, "bg_n": len(bg), "bg_median": None, "pct": None}
    arr = np.asarray(bg, dtype=float)
    pct = float((arr < value).mean() + 0.5 * (arr == value).mean()) * 100.0
    return {"value": value, "bg_n": len(bg), "bg_median": round(float(np.median(arr)), 3),
            "bg_p95": round(float(np.percentile(arr, 95)), 3),
            "bg_p05": round(float(np.percentile(arr, 5)), 3), "pct": round(pct, 1)}


def _bool_stats(bg: list[int], value: int | None) -> dict:
    return {"value": value, "bg_n": len(bg),
            "bg_true_share": round(float(np.mean(bg)), 3) if bg else None}


def measure(mask_path: Path, lat: float, lon: float, templates: list[str], *,
            background_masks: list[Path] | None = None, factor: float = 1.4,
            exclude_km: float = 1.5, n_background: int = 60, seed: int = 7,
            grid_max: int = 320, pad: float = 0.07, own_background: bool = True) -> dict:
    water, pixel_m, transform, crs = ev.read_water(mask_path)
    px = ev.lonlat_to_pixel(transform, crs, lon, lat)
    px, xue_shift_m = ev.snap_to_island(water, pixel_m, px)
    bgs = []
    for path in (background_masks or []):
        bg_water, bg_pixel_m, bg_transform, bg_crs = ev.read_water(path)
        # окно-кандидат в координатах фоновой маски: острова ближе exclude_km в фон не берутся
        bgs.append((bg_water, bg_pixel_m,
                    ev.lonlat_to_pixel(bg_transform, bg_crs, lon, lat)))
    rng = np.random.default_rng(seed)
    rows = []
    for name in templates:
        tpl = catalog.load(name)
        window_km = ev.window_km_small_for(tpl, factor)
        scale = ev.text_scale_for(tpl, window_km)
        if window_km is None or scale is None:
            continue
        grid = max(ev.MIN_NATIVE_PX, min(grid_max, int(round(window_km * 1000.0 / pixel_m))))
        km_per_px = window_km / grid
        target = ev.window_around(water, pixel_m, window_km, grid, px)
        if target is None:
            raise SystemExit(f"окно {window_km} км не помещается в маску {mask_path}")
        water_t = overlay.load_mask(tpl.mask_path, grid)
        within_t = overlay.hull_mask(water_t, pad=pad)
        fit = overlay.fit(water_t, target, xue=tpl.xue, scales=(scale,), refine=True,
                          within=within_t, anchor_xue=True)
        fwd = forward_axis(tpl, grid, fit.rotate_deg)
        site = shape_numbers(ev.site_islands(target), target, km_per_px, fwd)

        tiles = []
        if own_background:
            tiles = ev.island_tiles(water, pixel_m, window_km, grid, [(px, exclude_km)], rng,
                                    n_background)
        for bg_water, bg_px, cand_px in bgs:
            if len(tiles) >= n_background:
                break
            excl = [(cand_px, exclude_km)] if exclude_km and exclude_km > 0 else []
            tiles += ev.island_tiles(bg_water, bg_px, window_km, grid, excl, rng,
                                     n_background - len(tiles))
        tiles = tiles[:n_background]
        bg_vals: dict[str, list] = {k: [] for k in
                                    ("sectors8", "axis_share", "bar_behind", "lake_round",
                                     "spacing_km", "spacing_ok")}
        bg_bool: dict[str, list] = {"bar_behind": [], "lake_round": []}
        for tile in tiles:
            bg_fit = overlay.fit(water_t, tile, xue=tpl.xue, scales=(scale,), refine=False,
                                 within=within_t, anchor_xue=True)
            bg_fwd = forward_axis(tpl, grid, bg_fit.rotate_deg)
            nums = shape_numbers(ev.site_islands(tile), tile, km_per_px, bg_fwd)
            for key in ("sectors8", "axis_share", "spacing_km"):
                if nums[key] is not None:
                    bg_vals[key].append(nums[key])
            bg_vals["spacing_ok"].append(nums["spacing_ok"])
            for key in ("bar_behind", "lake_round"):
                if nums[key] is not None:
                    bg_vals[key].append(nums[key])
                    bg_bool[key].append(nums[key])
        row = {"template": name, "window_km": window_km, "grid": grid,
               "rotate_deg": fit.rotate_deg, "forward_deg": round(fwd, 1),
               "xue_shift_m": xue_shift_m, "site": site, "stats": {}}
        st = row["stats"]
        st["axis_share"] = _num_stats(bg_vals["axis_share"], site["axis_share"])
        st["sectors8"] = _num_stats(bg_vals["sectors8"], site["sectors8"])
        st["spacing_km"] = _num_stats(bg_vals["spacing_km"], site["spacing_km"])
        st["spacing_ok"] = _bool_stats(bg_vals["spacing_ok"], site["spacing_ok"])
        st["bar_behind"] = _bool_stats(bg_bool["bar_behind"], site["bar_behind"])
        st["lake_round"] = _bool_stats(bg_bool["lake_round"], site["lake_round"])
        rows.append(row)
    return {"mask": str(mask_path), "lat": lat, "lon": lon, "pixel_m": float(pixel_m),
            "xue_shift_m": xue_shift_m,
            "background_masks": [str(p) for p in (background_masks or [])], "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description="Мера по устройству формы 湖蕩聚砂 (лист 21)")
    ap.add_argument("--mask", required=True)
    ap.add_argument("--at", required=True, help="lat,lon — точка 穴 (центр окна)")
    ap.add_argument("--title", default="")
    ap.add_argument("--templates", default="T-001,T-004")
    ap.add_argument("--background-mask", action="append", default=[])
    ap.add_argument("--factor", type=float, default=1.4)
    ap.add_argument("--exclude-km", type=float, default=1.5)
    ap.add_argument("--n-background", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--grid-max", type=int, default=320)
    ap.add_argument("--no-own-background", action="store_true",
                    help="фон только из --background-mask (маски других озёр), своя маска не берётся")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    lat, lon = parse_point(args.at)
    result = measure(Path(args.mask), lat, lon,
                     [n.strip() for n in args.templates.split(",") if n.strip()],
                     background_masks=[Path(p) for p in args.background_mask],
                     factor=args.factor, exclude_km=args.exclude_km,
                     n_background=args.n_background, seed=args.seed, grid_max=args.grid_max,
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
        s, st = row["site"], row["stats"]
        print(f"  {row['template']}: окно {row['window_km']:g} км, островов {s['islands_n']} "
              f"(вытянутых {s['elongated_n']}), поворот {row['rotate_deg']}°, 朝 {row['forward_deg']}°")
        if s["axis_measured"]:
            axis_txt = (f"axis_share {s['axis_share']} (медиана {st['axis_share']['bg_median']}, "
                        f"перц. {st['axis_share']['pct']} %)")
        else:
            axis_txt = (f"axis_share не измерено (вытянутых {s['elongated_n']} < "
                        f"{s['axis_min_elongated']})")
        print(f"      sectors8 {s['sectors8']} (фон медиана {st['sectors8']['bg_median']}, "
              f"перц. {st['sectors8']['pct']} %); {axis_txt} — ОСНОВНАЯ; spacing {s['spacing_km']} км "
              f"({s['spacing_ok']}; медиана {st['spacing_km']['bg_median']}, перц. "
              f"{st['spacing_km']['pct']} %)")
        print(f"      bar_behind {s['bar_behind']} (доля фона {st['bar_behind']['bg_true_share']}); "
              f"lake_round {s['lake_round']} (вода в кольце {s['water_ring']}, доля фона "
              f"{st['lake_round']['bg_true_share']})")
    if args.json:
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
        print(f"json: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
