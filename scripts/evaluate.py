#!/usr/bin/env python3
"""Протокол оценки: место шаблона в фоне, положительный контроль, островная маска.

    python scripts/evaluate.py --out docs/evaluation.md --json docs/evaluation.json \
        --example new-york:/tmp/sil-ny/water_mask.tif:40.706,-74.009 \
        --place hamburg:/tmp/bg/hamburg/water_mask.tif:53.545,9.98 \
        ...

Устройство протокола (правки по ревью 29.11):

1. **Окно по масштабу формы.** Размер окна берётся из `rules.scale_km` шаблона с запасом:
   `window = scale_max × 1,4`. Одно окно на все формы нельзя: 连珠 на 20–30 км в окне 12 км
   разрезается пополам, и «один остров вместо шести» — свойство окна, а не формы.
2. **Фон по миру и без перекрытий.** Случайные *неперекрывающиеся* окна того же размера из
   речных и прибрежных масок по миру; окна ближе `--exclude-km` к примеру исключаются, чтобы
   фон не содержал сам проверяемый участок.
3. **Обе меры с явным направлением.** IoU — больше лучше; chamfer — меньше лучше. Перцентиль
   всегда означает: «доля фоновых окон, которые ХУЖЕ нашего» (для chamfer — с большим
   расстоянием). Тогда 90 % = лучше 90 % фона по этой мере.
4. **Островная маска.** У островных форм сравнивается суша внутри воды; картинка маски
   сохраняется рядом с отчётом, число и площади островов печатаются — иначе «один остров»
   невозможно проверить.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from waterdragon import catalog, overlay  # noqa: E402
from waterdragon.render import SIZE, island_mask as graph_island_mask  # noqa: E402

# Шаблон и участок, на котором он проверяется (совпадает с examples/).
TEMPLATE_PLACE = {
    "T-001": "new-york",
    "T-002": "st-petersburg",
    "T-003": "astana",
    "T-004": "new-york",
    "T-005": "new-york",
}
ISLAND_FORMS = {"T-001", "T-004"}     # 湖蕩聚砂格: суть в островах, а не в воде


def read_water(path: Path):
    """Маска воды из GeoTIFF и её геометрия: ячейка в метрах, преобразование и СК растра."""
    import rasterio

    with rasterio.open(path) as ds:
        arr = ds.read(1)
        transform = tuple(ds.transform)[:6]
        crs = ds.crs
    limit = 127 if arr.max() > 1 else 0
    return arr > limit, abs(transform[0]), transform, crs


def lonlat_to_pixel(transform, crs, lon: float, lat: float) -> tuple[float, float]:
    """Градусы → столбец и строка растра.

    Здесь легко ошибиться и получить «окно у края»: c/f в аффинном преобразовании — это
    координаты в СК растра (метры UTM), а не градусы. Поэтому координата сначала переводится
    в СК растра, и только потом раскладывается по преобразованию.
    """
    import rasterio.warp
    from rasterio.crs import CRS

    xs, ys = rasterio.warp.transform(CRS.from_epsg(4326), crs, [lon], [lat])
    a, b, c, d, e, f = transform
    det = a * e - b * d
    dx = xs[0] - c
    dy = ys[0] - f
    col = (e * dx - b * dy) / det
    row = (-d * dx + a * dy) / det
    return col, row


def _resize(mask: np.ndarray, size: int) -> np.ndarray:
    from PIL import Image

    img = Image.fromarray((mask * 255).astype("uint8"), mode="L").resize(
        (size, size), Image.Resampling.BILINEAR)
    return np.asarray(img) > 127


def crop_at(water: np.ndarray, pixel_m: float, km: float, size: int,
            y0: int, x0: int) -> np.ndarray | None:
    side = int(round(km * 1000.0 / pixel_m))
    if y0 < 0 or x0 < 0 or y0 + side > water.shape[0] or x0 + side > water.shape[1]:
        return None
    return _resize(water[y0:y0 + side, x0:x0 + side], size)


def window_around(water: np.ndarray, pixel_m: float, km: float, size: int,
                  centre: tuple[float, float]) -> np.ndarray | None:
    side = int(round(km * 1000.0 / pixel_m))
    h, w = water.shape
    if side >= min(h, w):
        return None
    cy, cx = int(centre[1]), int(centre[0])
    y0 = min(max(cy - side // 2, 0), h - side)
    x0 = min(max(cx - side // 2, 0), w - side)
    return crop_at(water, pixel_m, km, size, y0, x0)


def background_tiles(water: np.ndarray, pixel_m: float, km: float, size: int,
                     exclude: list[tuple[tuple[float, float], float]],
                     rng: np.random.Generator, limit: int) -> list[np.ndarray]:
    """Неперекрывающиеся окна-плитки, кроме тех, что задевают районы примеров."""
    side = int(round(km * 1000.0 / pixel_m))
    h, w = water.shape
    if side >= min(h, w):
        return []
    spots = [(y, x) for y in range(0, h - side + 1, side) for x in range(0, w - side + 1, side)]
    rng.shuffle(spots)
    out: list[np.ndarray] = []
    for y, x in spots:
        if len(out) >= limit:
            break
        cy, cx = y + side / 2.0, x + side / 2.0
        if any(math.hypot(cx - ex, cy - ey) * pixel_m / 1000.0 < radius
               for (ex, ey), radius in exclude):
            continue
        window = crop_at(water, pixel_m, km, size, y, x)
        if window is None or window.mean() < 0.02:
            continue                      # сухое окно ничего не проверяет
        out.append(window)
    return out


def snap_to_island(water: np.ndarray, pixel_m: float, centre: tuple[float, float],
                   max_m: float = 50.0) -> tuple[tuple[float, float], float | None]:
    """Сдвиг 穴 на ближайший остров не дальше `max_m` метров; 0,0 — точка уже на острове.

    Нужен там, где 穴 задана координатой и может попасть в воду: 小瀛洲 — остров-кольцо с
    прудами внутри, точка 30.24124, 120.14048 в воде в 10 м от суши. `None` — острова в
    пределах допуска нет, точка остаётся как была. Возвращает (новый px, shift_m).
    """
    islands = site_islands(water)
    ys, xs = np.nonzero(islands)
    if xs.size == 0:
        return centre, None
    d = np.hypot(xs - float(centre[0]), ys - float(centre[1]))
    i = int(np.argmin(d))
    shift_m = float(d[i]) * pixel_m
    if shift_m <= 0.0:
        return (float(xs[i]), float(ys[i])), 0.0
    if shift_m > max_m:
        return centre, None
    return (float(xs[i]), float(ys[i])), round(shift_m, 1)


def island_centres(water: np.ndarray, pixel_m: float, min_km2: float = 0.004) -> list[tuple[float, float]]:
    """Центроиды островов маски (суша, не связанная с рамкой) — для фона с закреплённой 穴.

    Остров — полигон суши, не касающийся рамки; площадь не меньше `min_km2`. Полигоны даёт
    rasterio.features.shapes (GDAL), это в разы быстрее numpy-заливки по 5000² маске.
    """
    from rasterio.features import shapes
    from shapely.geometry import shape

    h, w = water.shape
    out: list[tuple[float, float]] = []
    for geom, value in shapes(water.astype("uint8"), mask=~water):
        if value != 0:
            continue
        poly = shape(geom)
        minx, miny, maxx, maxy = poly.bounds
        if minx <= 0 or miny <= 0 or maxx >= w - 1 or maxy >= h - 1:
            continue
        if poly.area * pixel_m * pixel_m / 1e6 < min_km2:
            continue
        c = poly.centroid
        out.append((float(c.x), float(c.y)))
    return out


def island_tiles(water: np.ndarray, pixel_m: float, km: float, size: int,
                 exclude: list[tuple[tuple[float, float], float]],
                 rng: np.random.Generator, limit: int,
                 centres: list[tuple[float, float]] | None = None) -> list[np.ndarray]:
    """Окна той же величины, центр каждого — случайный остров маски (фон для anchored).

    У 湖蕩聚砂 穴 стоит на острове; случайный центр окна почти всегда на воде, и фон
    вырождается (медиана ~0). Здесь сравнивается «остров участка против случайного острова».
    """
    side = int(round(km * 1000.0 / pixel_m))
    h, w = water.shape
    if side >= min(h, w):
        return []
    if centres is None:
        centres = island_centres(water, pixel_m)
    out: list[np.ndarray] = []
    for idx in rng.permutation(len(centres)):
        if len(out) >= limit:
            break
        cx, cy = centres[int(idx)]
        x0 = int(round(cx - side / 2.0))
        y0 = int(round(cy - side / 2.0))
        if x0 < 0 or y0 < 0 or x0 + side > w or y0 + side > h:
            continue                      # остров у края маски: окно не помещается
        if any(math.hypot(x0 + side / 2.0 - ex, y0 + side / 2.0 - ey) * pixel_m / 1000.0 < radius
               for (ex, ey), radius in exclude):
            continue
        window = crop_at(water, pixel_m, km, size, y0, x0)
        if window is None or window.mean() < 0.02:
            continue
        out.append(window)
    return out


def _flood(mask: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    reach = seeds & mask
    while True:
        grow = np.zeros_like(reach)
        grow[1:, :] |= reach[:-1, :]
        grow[:-1, :] |= reach[1:, :]
        grow[:, 1:] |= reach[:, :-1]
        grow[:, :-1] |= reach[:, 1:]
        grow = (grow & mask) | reach
        if np.array_equal(grow, reach):
            return reach
        reach = grow


def site_islands(water: np.ndarray, min_px: int = 4) -> np.ndarray:
    """Острова: суша, не связанная с рамкой окна, площадью не меньше `min_px` ячеек."""
    land = ~water
    border = np.zeros_like(land)
    border[0, :] = border[-1, :] = True
    border[:, 0] = border[:, -1] = True
    inside = land & ~_flood(land, border)
    if not inside.any():
        return inside
    return _drop_small(inside, min_px)


def _drop_small(mask: np.ndarray, min_px: int) -> np.ndarray:
    out = np.zeros_like(mask)
    seen = np.zeros_like(mask)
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
        if len(blob) >= min_px:
            for cy, cx in blob:
                out[cy, cx] = True
    return out


def island_stats(mask: np.ndarray, km_per_px: float, min_px: int = 4) -> list[dict]:
    """Площади островов: без этого «один остров» нельзя ни проверить, ни объяснить."""
    seen = np.zeros_like(mask)
    out = []
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        stack = [(int(y), int(x))]
        seen[y, x] = True
        size = 0
        while stack:
            cy, cx = stack.pop()
            size += 1
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] \
                        and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        area = size * (km_per_px ** 2)
        out.append({"px": size, "km2": round(area, 3)})
    return sorted(out, key=lambda item: -item["km2"])


def template_islands(template: catalog.Template, size: int) -> np.ndarray:
    return _resize(graph_island_mask(template.graph, SIZE), size)


def window_km_for(template: catalog.Template, factor: float) -> float:
    return round(max(template.scale_km) * factor, 1)


def template_island_spacing(template: catalog.Template) -> float | None:
    """Медианный шаг между соседними островами рисунка в долях стороны шаблона (0..1).

    Считается по центрам узлов `island` в graph.json: для каждого острова — расстояние до
    ближайшего соседа, медиана. На T-004 жемчужины стоят через 0,14 (71,7 px из 512), на
    T-001 — через 0,248 (127 px). Это шаг *между песками* с листа 21, а не размер формы.
    """
    nodes = [n for n in (template.graph.get("nodes") or []) if n.get("kind") == "island"]
    if len(nodes) < 2:
        return None
    nearest: list[float] = []
    for i, a in enumerate(nodes):
        nearest.append(min(
            math.hypot(float(a["x"]) - float(b["x"]), float(a["y"]) - float(b["y"]))
            for j, b in enumerate(nodes) if j != i))
    nearest.sort()
    mid = len(nearest) // 2
    return nearest[mid] if len(nearest) % 2 else (nearest[mid - 1] + nearest[mid]) / 2.0


def window_km_small_for(template: catalog.Template, factor: float) -> float | None:
    """Окно в масштабе текста: (1 / шаг островов) × шаг_км × factor.

    `rules.scale_text_km` — шаг между соседними песками (半里–里 ≈ 0,3–0,6 км), не размер
    формы. Размер шаблона = шаг / island_spacing, окно = max(шаг) × factor / spacing:
    T-004 — 0,6 × 1,4 / 0,14 = 6,0 км; T-001 — 0,6 × 1,4 / 0,248 = 3,4 км.
    `scale_km` — городской перенос (OneTree); None — масштаба текста нет.
    """
    span = template.scale_text_km
    spacing = template_island_spacing(template)
    if not span or not spacing:
        return None
    return round(max(span) * factor / spacing, 1)


def text_scale_for(template: catalog.Template, window_km: float | None) -> float | None:
    """Масштаб шаблона в окне: sqrt(шаг_min × шаг_max) / spacing / окно (≈0,505)."""
    span = template.scale_text_km
    spacing = template_island_spacing(template)
    if not span or not spacing or not window_km:
        return None
    return round(math.sqrt(span[0] * span[1]) / spacing / window_km, 3)


def pixel_m_for(window_km: float, size: int) -> float:
    """Размер пикселя сетки расчёта, м: окно пишется рядом с ним в протоколе."""
    return round(window_km * 1000.0 / size, 2)


MIN_NATIVE_PX = 100     # меньше этого окно не меряет форму: она займёт по несколько пикселей


def scale_is_measured(window_km: float, size: int, mask_pixel_m: float) -> bool:
    """Мерит ли сетка форму в этом окне.

    Два условия: (1) сетка не мельче 0,8× исходной маски — иначе увеличение деталей не
    добавляет, только сглаживает; (2) в окне не меньше 100 нативных пикселей по стороне —
    на маске 30 м окно 1,4 км это 47×47, пески в сотни метров занимают по несколько
    пикселей, это не мерка; на маске 10 м (OSM water, `--cell 10`) — 140×140, мерка.
    """
    native_px = window_km * 1000.0 / mask_pixel_m
    return pixel_m_for(window_km, size) >= 0.8 * mask_pixel_m and native_px >= MIN_NATIVE_PX


def distort(mask: np.ndarray, angle: float, scale: float, shift: tuple[float, float],
            noise: float, rng: np.random.Generator) -> np.ndarray:
    rot = overlay._rotate_zoom(mask, angle, scale)
    shifted = overlay._shift_mask(rot, shift[0], shift[1])
    flip = rng.random(shifted.shape) < noise
    return shifted ^ flip


def worse_share(values: list[float], value: float, *, lower_is_better: bool) -> float:
    """Доля фона, которая ХУЖЕ нашего значения (для chamfer — с большим расстоянием)."""
    if not values:
        return float("nan")
    arr = np.asarray(values, dtype=float)
    return 100.0 * float((arr > value).mean() if lower_is_better else (arr < value).mean())


def save_island_image(path: Path, window: np.ndarray, islands: np.ndarray,
                      title: str) -> None:
    """Картинка маски. Подпись — только латиницей: у шрифта PIL нет кириллицы (получаются «тофу»)."""
    from PIL import Image, ImageDraw

    rgb = np.zeros((*window.shape, 3), dtype="uint8")
    rgb[:] = (244, 239, 226)                    # суша
    rgb[window] = (18, 48, 79)                  # вода
    rgb[islands] = (176, 58, 46)                # острова
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img.width - 1, 26], fill=(255, 255, 255))
    draw.text((6, 7), title, fill=(20, 20, 20))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="docs/evaluation.md")
    ap.add_argument("--json", default="docs/evaluation.json")
    ap.add_argument("--example", action="append", required=True,
                    metavar="ИМЯ:ПУТЬ:lat,lon", help="маски, на которых проверяются примеры")
    ap.add_argument("--place", action="append", required=True,
                    metavar="ИМЯ:ПУТЬ:lat,lon", help="фон: реки и побережья по миру")
    ap.add_argument("--window-factor", type=float, default=1.4)
    ap.add_argument("--exclude-km", type=float, default=20.0)
    ap.add_argument("--n-background", type=int, default=60)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--templates", default="T-001,T-002,T-003,T-004,T-005")
    ap.add_argument("--island-image", default="docs/islands-new-york.png")
    args = ap.parse_args()

    def load(spec: str) -> tuple[str, dict]:
        name, path, coords = spec.split(":")
        lat, lon = (float(v) for v in coords.split(","))
        water, pixel_m, transform, crs = read_water(Path(path))
        return name, {"water": water, "pixel_m": pixel_m,
                      "px": lonlat_to_pixel(transform, crs, lon, lat),
                      "lat": lat, "lon": lon}

    examples = dict(load(spec) for spec in args.example)
    places = dict(load(spec) for spec in args.place)
    rng = np.random.default_rng(args.seed)
    templates = [catalog.load(name.strip()) for name in args.templates.split(",")]

    rows, island_rows, control_rows, island_notes = [], [], [], []
    for template in templates:
        name = TEMPLATE_PLACE.get(template.name)
        example = examples.get(name)
        if example is None:
            print(f"{template.name}: нет маски примера {name} в --example, пропуск")
            continue
        window_km = window_km_for(template, args.window_factor)
        scale = round(math.sqrt(template.scale_km[0] * template.scale_km[1]) / window_km, 3)

        water_t = overlay.load_mask(template.mask_path, args.size)
        within_t = overlay.hull_mask(water_t)
        target = window_around(example["water"], example["pixel_m"], window_km, args.size,
                               example["px"])
        found = overlay.fit(water_t, target, xue=template.xue, scales=(scale,), refine=True,
                            within=within_t)

        exclude = [((example["px"][0], example["px"][1]), args.exclude_km)]
        per_place = max(1, args.n_background // max(1, len(places)))
        bg_iou: list[float] = []
        bg_chamfer: list[float] = []
        for _, item in places.items():
            for window in background_tiles(item["water"], item["pixel_m"], window_km,
                                           args.size, exclude, rng, per_place):
                bg = overlay.fit(water_t, window, xue=template.xue, scales=(scale,),
                                 refine=False, within=within_t)
                bg_iou.append(bg.iou)
                bg_chamfer.append(bg.chamfer_px)

        rows.append({
            "template": template.name, "place": name, "window_km": window_km,
            "pixel_m": pixel_m_for(window_km, args.size),
            "mask_px_m": round(float(example["pixel_m"]), 2),
            "scale": scale, "iou": round(found.iou, 3), "chamfer": round(found.chamfer_px, 1),
            "rotate": found.rotate_deg, "bg_n": len(bg_iou),
            "centre_px": [round(example["px"][0], 1), round(example["px"][1], 1)],
            "bg_iou_median": round(float(np.median(bg_iou)), 3) if bg_iou else float("nan"),
            "bg_iou_p95": round(float(np.percentile(bg_iou, 95)), 3) if bg_iou else float("nan"),
            "chamfer_km": round(found.chamfer_px * window_km / args.size, 2),
            "pct_iou": round(worse_share(bg_iou, found.iou, lower_is_better=False), 1),
            "bg_chamfer_median": round(float(np.median(bg_chamfer)), 1) if bg_chamfer else float("nan"),
            "pct_chamfer": round(worse_share(bg_chamfer, found.chamfer_px, lower_is_better=True), 1),
        })

        small_km = window_km_small_for(template, args.window_factor)
        span = template.scale_text_km
        if small_km and span:
            small_scale = text_scale_for(template, small_km)
            if small_scale is not None:
                mask_px = float(example["pixel_m"])
                native_px = int(round(small_km * 1000.0 / mask_px))
                # сетка не крупнее args.size и не мельче нативной
                grid = max(MIN_NATIVE_PX, min(args.size, native_px))
                small = {"window_km": small_km, "scale": small_scale, "grid": grid,
                         "grid_px_m": pixel_m_for(small_km, grid),
                         "mask_px_m": round(mask_px, 2), "native_px": native_px,
                         "measured": False}
                if scale_is_measured(small_km, grid, mask_px):
                    small_target = window_around(example["water"], mask_px, small_km,
                                                 grid, example["px"])
                    if small_target is not None:
                        small_water_t = overlay.load_mask(template.mask_path, grid)
                        small_fit = overlay.fit(small_water_t, small_target, xue=template.xue,
                                                scales=(small_scale,), refine=True,
                                                within=overlay.hull_mask(small_water_t))
                        small.update(measured=True, iou=round(small_fit.iou, 3),
                                     chamfer=round(small_fit.chamfer_px, 1))
                if not small["measured"]:
                    small["reason"] = (
                        f"маска {mask_px:g} м: окно {small_km:g} км = {native_px}×{native_px} "
                        f"нативных пикселей (сетка {grid}², {small['grid_px_m']:g} м/пиксель) — "
                        f"меньше {MIN_NATIVE_PX} нативных пикселей или сетка мельче маски; "
                        f"нужна вода точнее {mask_px:g} м, напр. OSM water polygons (--cell 10)")
                rows[-1]["small_window"] = small

        if template.name in ISLAND_FORMS:
            isl_t = template_islands(template, args.size)
            isl_within = overlay.hull_mask(isl_t)
            isl_s = site_islands(target)
            km_per_px = window_km / args.size
            stats = island_stats(isl_s, km_per_px)
            bg_isl: list[float] = []
            for _, item in places.items():
                for window in background_tiles(item["water"], item["pixel_m"], window_km,
                                               args.size, exclude, rng, max(1, per_place // 3)):
                    isl_w = site_islands(window)
                    if not isl_w.any():
                        continue
                    bg_fit = overlay.fit(isl_t, isl_w, xue=template.xue, scales=(scale,),
                                         refine=False, within=isl_within)
                    bg_isl.append(bg_fit.iou)
            iou_isl = 0.0
            if isl_t.any() and isl_s.any():
                iou_isl = overlay.fit(isl_t, isl_s, xue=template.xue, scales=(scale,),
                                      refine=True, within=isl_within).iou
            island_rows.append({
                "template": template.name, "place": name, "iou": round(iou_isl, 3),
                "bg_median": round(float(np.median(bg_isl)), 3) if bg_isl else float("nan"),
                "bg_n": len(bg_isl),
                "pct": round(worse_share(bg_isl, iou_isl, lower_is_better=False), 1),
                "islands_template": int(_count(isl_t)), "islands_site": int(len(stats)),
                "areas_site": [item["km2"] for item in stats[:6]],
            })
            if template.name == "T-001" and Path(args.island_image):
                save_island_image(Path(args.island_image), target, isl_s,
                                  f"{template.name} New York: water=blue land=beige "
                                  f"islands=red | window {window_km:g} km | {len(stats)} islands")
                island_notes.append({
                    "place": name, "window_km": window_km, "grid": args.size,
                    "km_per_px": round(km_per_px, 3), "count": len(stats),
                    "areas": [item["km2"] for item in stats[:8]],
                    "image": str(args.island_image),
                })

        angle, k = 25.0, 0.9
        for noise in (0.0, 0.02):
            fake = distort(water_t, angle, k, (9.0, -6.0), noise,
                           np.random.default_rng(args.seed))
            got = overlay.fit(water_t, fake, xue=template.xue, scales=(k,), refine=True,
                              within=within_t)
            err = min(abs(got.rotate_deg - angle), 360 - abs(got.rotate_deg - angle))
            control_rows.append({"template": template.name, "noise": noise,
                                 "angle_true": angle, "angle_found": got.rotate_deg,
                                 "angle_err": round(err, 1), "iou": round(got.iou, 3)})
        print(f"{template.name}: окно {window_km} км, IoU {found.iou:.3f} "
              f"(перцентиль {rows[-1]['pct_iou']}), chamfer {found.chamfer_px:.1f} "
              f"(перцентиль {rows[-1]['pct_chamfer']}), фон n={len(bg_iou)}")

    write_report(Path(args.out), rows, island_rows, control_rows, island_notes, args)
    if args.json:
        Path(args.json).write_text(json.dumps(
            {"params": {"window_factor": args.window_factor, "size": args.size,
                        "n_background": args.n_background, "exclude_km": args.exclude_km,
                        "seed": args.seed},
             "water": rows, "islands": island_rows, "control": control_rows,
             "island_notes": island_notes}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"отчёт: {args.out}")
    return 0


def _count(mask: np.ndarray) -> int:
    seen = np.zeros_like(mask)
    n = 0
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        n += 1
        stack = [(int(y), int(x))]
        seen[y, x] = True
        while stack:
            cy, cx = stack.pop()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] \
                        and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
    return n


def write_report(path: Path, rows, island_rows, control_rows, island_notes, args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Протокол оценки шаблонов",
        "",
        "Числа — справка рядом с рисунком; выбор формы остаётся за специалистом.",
        "",
        "## Условия",
        "",
        f"- окно участка: **из `rules.scale_km` шаблона × {args.window_factor:g}** "
        "(у каждой формы своё, см. таблицу);",
        f"- масштаб шаблона в окне: `sqrt(scale_km) / окно`;",
        f"- фон: до {args.n_background} **неперекрывающихся** окон того же размера из {len(args.place)} "
        f"речных и прибрежных масок по миру; окна ближе {args.exclude_km:g} км к примеру исключены;",
        f"- сетка расчёта: {args.size}²; размер пикселя = окно / {args.size} и пишется в таблицах "
        "рядом с окном. Сетка мельче исходной маски не мерит: увеличение деталей не добавляет;",
        "- повторов и подгонки нет: масштаб берётся из `rules.scale_km`, поворот ищется по сетке 30°.",
        "",
        "## Вода: место в фоне",
        "",
        "| Шаблон | Участок | Окно, км | Пиксель, м | Масштаб | IoU | Фон: медиана | Фон: 95 % | "
        "**Перцентиль IoU** | chamfer, px | chamfer, км | Фон: медиана | **Перцентиль chamfer** |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['template']} | {r['place']} | {r['window_km']:g} | "
                     f"{r.get('pixel_m', '—')} | {r['scale']} | "
                     f"**{r['iou']}** | {r['bg_iou_median']} | {r['bg_iou_p95']} | "
                     f"**{r['pct_iou']} %** (n={r['bg_n']}) | {r['chamfer']} | "
                     f"{r['chamfer_km']} | {r['bg_chamfer_median']} | **{r['pct_chamfer']} %** |")

    if island_rows:
        lines += ["", "## Острова (湖蕩聚砂格: суша внутри воды)", "",
                  "| Шаблон | Участок | IoU островов | Фон: медиана | Перцентиль | "
                  "Островов в шаблоне | Островов на участке | Площади на участке, км² |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in island_rows:
            areas = ", ".join(f"{a:g}" for a in r["areas_site"]) or "—"
            lines.append(f"| {r['template']} | {r['place']} | **{r['iou']}** | {r['bg_median']} | "
                         f"{r['pct']} % (n={r['bg_n']}) | {r['islands_template']} | "
                         f"{r['islands_site']} | {areas} |")
    small_rows = [r for r in rows if r.get("small_window")]
    if small_rows:
        lines += ["", "## Текстовый масштаб (сотни метров, `rules.scale_text_km`)", "",
                  "Окно из `scale_text_km` × factor: у 湖蕩聚砂 пески стоят в 半里–里 (≈0,3–0,6 км) "
                  "друг от друга, форма — в сотни метров; `scale_km` — городской перенос (OneTree).",
                  "", "| Шаблон | Участок | Окно, км | Сетка | Пиксель сетки, м | Маска, м | "
                  "Нативных px | Масштаб | IoU | chamfer, px |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        small_notes: list[str] = []
        for r in small_rows:
            s = r["small_window"]
            if s.get("measured"):
                tail = f"{s['iou']} | {s['chamfer']} |"
            else:
                tail = "не измерено | — |"
                small_notes.append(f"- {r['template']} ({r['place']}): {s['reason']}.")
            lines.append(f"| {r['template']} | {r['place']} | {s['window_km']:g} | "
                         f"{s.get('grid', '—')}² | {s['grid_px_m']:g} | {s['mask_px_m']:g} | "
                         f"{s['native_px']}×{s['native_px']} | {s['scale']} | {tail}")
        if small_notes:
            lines += ["", *small_notes]

    if island_notes:
        lines += ["", "## Маска островов: что видно глазами", ""]
        for note in island_notes:
            threshold = 4 * note["km_per_px"] ** 2
            lines.append(f"- окно {note['window_km']:g} км, сетка {note['grid']}², "
                         f"{note['km_per_px']:.3f} км/пиксель → порог острова "
                         f"{threshold:.3f} км² (4 ячейки); найдено **{note['count']}**, "
                         f"площади (км²) — {', '.join(f'{a:g}' for a in note['areas']) or '—'}; "
                         f"картинка — `{note['image']}`.")
        lines += ["",
                  "Порог считается, а не назначается: остров меньше 4 ячеек отбрасывается как шум "
                  "растеризации. Поэтому мелкие острова (Либерти ≈ 0,06 км², Эллис ≈ 0,1 км²) "
                  "попадают в счёт только тогда, когда сетка окна мельче порога; на грубой сетке "
                  "их отсутствие — свойство сетки, а не воды. Первый прогон давал «один остров» "
                  "не из-за этого: окно тогда центрировалось по ошибке (метры UTM принимались за "
                  "градусы) и прижималось к краю маски — см. раздел «Что было исправлено» ниже."]

    if control_rows:
        lines += ["", "## Положительный контроль (проверяет поиск, а не форму)", "",
                  "Из маски шаблона собран «участок»: поворот 25°, масштаб 0,9, сдвиг (9, −6) px, шум.",
                  "", "| Шаблон | Шум | Поворот задан | Найден | Ошибка | IoU |",
                  "|---|---|---|---|---|---|"]
        for r in control_rows:
            lines.append(f"| {r['template']} | {r['noise']:.0%} | {r['angle_true']}° | "
                         f"{r['angle_found']:.0f}° | {r['angle_err']}° | **{r['iou']}** |")

    lines += ["", "## Как читать числа", "",
              "- **Перцентиль = доля фона, который ХУЖЕ нашего значения.** Для IoU хуже — меньше; "
              "для chamfer хуже — больше. Перцентиль 90 % значит «лучше 90 % фоновых окон».",
              "- Обе меры обязательны: IoU чувствителен к площади, chamfer — к границам. Форма "
              "может «залить» воду (IoU высокий) и не совпасть границами (chamfer низкий) — это "
              "и есть «нет формы, есть площадь».",
              "- Сравнивать шаблоны между собой можно только при одинаковом окне; при разных окнах "
              "разница меряет окно.",
              "- Решение о форме — за специалистом: протокол отвечает лишь на вопрос "
              "«отличимо ли число от фона»."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
