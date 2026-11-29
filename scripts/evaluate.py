#!/usr/bin/env python3
"""Протокол оценки: можно ли вообще сравнивать шаблон с реальной водой по IoU.

Запуск:

    python scripts/evaluate.py --out docs/evaluation.md --window-km 12 --n-background 140 \
        --place new-york:/tmp/sil-ny/water_mask.tif:40.706,-74.009 \
        --place st-petersburg:<...>/water_mask.tif:59.944,30.306 \
        --place astana:/tmp/sil-astana/water_mask.tif:51.1694,71.4491

Что считается, и зачем именно так:

1. **Окно по масштабу формы.** Шаблон занимает `rules.scale_km`, поэтому окно берётся того же
   порядка (по умолчанию 12 км), а не 50 км: иначе и форма, и любой фон одинаково «не совпадают».
2. **Фон.** Сотня случайных окон того же размера из тех же масок: IoU любой гавани сам по себе
   не нулевой, и без распределения число 0,06 или 0,12 ничего не значит.
3. **Положительный контроль.** Из маски самого шаблона делается участок: поворот, масштаб, сдвиг,
   шум. Если поиск не находит своё же изображение, виноват поиск, а не форма.
4. **Островная маска.** У островных форм (湖蕩聚砂格) сравнивается суша внутри воды, а не вся вода:
   иначе результат определяется площадью акватории, а не рисунком.

Никаких выводов «эта форма лучше»: на выходе — место числа в фоне (перцентиль), и его читает
специалист.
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


def read_water(path: Path) -> tuple[np.ndarray, float, tuple[float, float, float, float, float, float]]:
    """Маска воды из GeoTIFF и её геометрия: размер ячейки в метрах и аффинное преобразование."""
    import rasterio

    with rasterio.open(path) as ds:
        arr = ds.read(1)
        transform = tuple(ds.transform)[:6]
    limit = 127 if arr.max() > 1 else 0
    return arr > limit, abs(transform[0]), transform


def _resize(mask: np.ndarray, size: int) -> np.ndarray:
    from PIL import Image

    img = Image.fromarray((mask * 255).astype("uint8"), mode="L").resize(
        (size, size), Image.Resampling.BILINEAR)
    return np.asarray(img) > 127


def crop_window(water: np.ndarray, pixel_m: float, km: float, size: int,
                top_left: tuple[int, int] | None = None,
                centre: tuple[float, float] | None = None,
                rng: np.random.Generator | None = None) -> np.ndarray | None:
    """Окно `km` × `km` из большой маски: либо по центру, либо случайное, либо по координатам."""
    side = int(round(km * 1000.0 / pixel_m))
    h, w = water.shape
    if side >= min(h, w):
        return None
    if centre is not None:
        cy, cx = int(centre[1]), int(centre[0])
        y0 = min(max(cy - side // 2, 0), h - side)
        x0 = min(max(cx - side // 2, 0), w - side)
    elif top_left is not None:
        y0 = min(max(top_left[0], 0), h - side)
        x0 = min(max(top_left[1], 0), w - side)
    else:
        rng = rng or np.random.default_rng(0)
        y0 = int(rng.integers(0, h - side + 1))
        x0 = int(rng.integers(0, w - side + 1))
    return _resize(water[y0:y0 + side, x0:x0 + side], size)


def _reach_from_border(water: np.ndarray) -> np.ndarray:
    """Суша, связанная с рамкой окна: всё остальное — острова внутри воды."""
    land = ~water
    reach = np.zeros_like(land)
    reach[0, :] = land[0, :]
    reach[-1, :] = land[-1, :]
    reach[:, 0] = land[:, 0]
    reach[:, -1] = land[:, -1]
    while True:
        grow = np.zeros_like(reach)
        grow[1:, :] |= reach[:-1, :]
        grow[:-1, :] |= reach[1:, :]
        grow[:, 1:] |= reach[:, :-1]
        grow[:, :-1] |= reach[:, 1:]
        grow &= land
        grow |= reach
        if np.array_equal(grow, reach):
            return reach
        reach = grow


def site_islands(water: np.ndarray, min_px: int = 6) -> np.ndarray:
    """Острова участка: суша, не связанная с рамкой, и не мельче `min_px` ячеек."""
    land = ~water
    inside = land & ~_reach_from_border(water)
    # мелочь — шум растеризации, а не остров
    if not inside.any():
        return inside
    out = np.zeros_like(inside)
    seen = np.zeros_like(inside)
    ys, xs = np.nonzero(inside)
    for y, x in zip(ys, xs):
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
                if 0 <= ny < inside.shape[0] and 0 <= nx < inside.shape[1] \
                        and inside[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if len(blob) >= min_px:
            for cy, cx in blob:
                out[cy, cx] = True
    return out


def template_islands(template: catalog.Template, size: int) -> np.ndarray:
    return _resize(graph_island_mask(template.graph, SIZE), size)


def form_scale_km(template: catalog.Template) -> float:
    lo, hi = template.scale_km
    return math.sqrt(lo * hi)          # геометрическая середина: и 3–12, и 10–30 дают одно число


def distort(mask: np.ndarray, angle: float, scale: float, shift: tuple[float, float],
            noise: float, rng: np.random.Generator) -> np.ndarray:
    """Положительный контроль: из маски шаблона делаем «участок» с известным подобием."""
    rot = overlay._rotate_zoom(mask, angle, scale)
    shifted = overlay._shift_mask(rot, shift[0], shift[1])
    flip = rng.random(shifted.shape) < noise
    return shifted ^ flip


def percentile(values: list[float], value: float) -> float:
    if not values:
        return float("nan")
    arr = np.asarray(values, dtype=float)
    return 100.0 * float((arr < value).mean())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="docs/evaluation.md")
    ap.add_argument("--json", default=None, help="сырые числа прогона (для повторной сверки)")
    ap.add_argument("--window-km", type=float, default=12.0)
    ap.add_argument("--n-background", type=int, default=140)
    ap.add_argument("--bg-per-place", type=int, default=0,
                    help="окон с каждого места; 0 — делить n-background поровну")
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--target-size", type=int, default=192)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--place", action="append", required=True,
                    metavar="ИМЯ:ПУТЬ:lat,lon")
    ap.add_argument("--templates", default="T-001,T-002,T-003,T-004,T-005")
    args = ap.parse_args()

    places = {}
    for raw in args.place:
        name, path, coords = raw.split(":")
        lat, lon = (float(v) for v in coords.split(","))
        water, pixel_m, transform = read_water(Path(path))
        # координаты участка → пиксель растра
        a, b, c, d, e, f = transform
        px = (lon - c) / a
        py = (lat - f) / e
        places[name] = {"water": water, "pixel_m": pixel_m, "px": (px, py),
                        "path": path, "lat": lat, "lon": lon}

    rng = np.random.default_rng(args.seed)
    templates = [catalog.load(name.strip()) for name in args.templates.split(",")]

    rows = []
    island_rows = []
    control_rows = []
    for template in templates:
        place_name = TEMPLATE_PLACE.get(template.name)
        place = places.get(place_name)
        if place is None:
            print(f"{template.name}: нет участка {place_name} в --place, пропуск")
            continue
        water_t = overlay.load_mask(template.mask_path, args.target_size)
        scale = form_scale_km(template) / args.window_km

        target = crop_window(place["water"], place["pixel_m"], args.window_km,
                             args.target_size, centre=place["px"])
        found = overlay.fit(water_t, target, xue=template.xue, scales=(round(scale, 3),),
                            refine=True)

        # фон: те же места, случайные окна того же размера
        per_place = args.bg_per_place or max(1, args.n_background // max(1, len(places)))
        water_small = overlay.load_mask(template.mask_path, args.size)
        bg_iou: list[float] = []
        bg_chamfer: list[float] = []
        for name, item in places.items():
            for _ in range(per_place):
                window = crop_window(item["water"], item["pixel_m"], args.window_km,
                                     args.size, rng=rng)
                if window is None or window.mean() < 0.02:
                    continue          # окно без воды ничего не проверяет
                bg = overlay.fit(water_small, window, xue=template.xue,
                                 scales=(round(scale, 3),), refine=False)
                bg_iou.append(bg.iou)
                bg_chamfer.append(bg.chamfer_px)

        rows.append({
            "template": template.name,
            "place": place_name,
            "window_km": args.window_km,
            "form_km": round(form_scale_km(template), 1),
            "scale": round(scale, 3),
            "iou": round(found.iou, 3),
            "chamfer": round(found.chamfer_px, 1),
            "rotate": found.rotate_deg,
            "bg_n": len(bg_iou),
            "bg_median": round(float(np.median(bg_iou)), 3) if bg_iou else float("nan"),
            "bg_p95": round(float(np.percentile(bg_iou, 95)), 3) if bg_iou else float("nan"),
            "bg_chamfer_median": round(float(np.median(bg_chamfer)), 1) if bg_chamfer else float("nan"),
            "bg_chamfer_p95": round(float(np.percentile(bg_chamfer, 95)), 1) if bg_chamfer else float("nan"),
            "pct": round(percentile(bg_iou, found.iou), 1),
            # chamfer меньше — лучше, поэтому перцентиль считается «с другого конца»
            "pct_chamfer": round(100.0 - percentile(bg_chamfer, found.chamfer_px), 1),
        })

        if template.name in ISLAND_FORMS:
            isl_t = template_islands(template, args.target_size)
            isl_s = site_islands(target)
            if isl_t.any() and isl_s.any():
                isl_fit = overlay.fit(isl_t, isl_s, xue=template.xue,
                                      scales=(round(scale, 3),), refine=True)
                bg_isl = []
                for name, item in places.items():
                    for _ in range(max(1, per_place // 2)):
                        window = crop_window(item["water"], item["pixel_m"], args.window_km,
                                             args.size, rng=rng)
                        if window is None or window.mean() < 0.02:
                            continue
                        isl_w = site_islands(window)
                        if not isl_w.any():
                            continue
                        bg = overlay.fit(_resize(isl_t, args.size), isl_w, xue=template.xue,
                                         scales=(round(scale, 3),), refine=False)
                        bg_isl.append(bg.iou)
                island_rows.append({
                    "template": template.name,
                    "place": place_name,
                    "iou": round(isl_fit.iou, 3),
                    "bg_median": round(float(np.median(bg_isl)), 3) if bg_isl else float("nan"),
                    "bg_n": len(bg_isl),
                    "pct": round(percentile(bg_isl, isl_fit.iou), 1),
                    "islands_template": int(_count_blobs(isl_t)),
                    "islands_site": int(_count_blobs(isl_s)),
                })

        # положительный контроль: шаблон, спрятанный в «участок»
        angle, k = 25.0, 0.9
        for noise in (0.0, 0.02):
            fake = distort(water_t, angle, k, (9.0, -6.0), noise,
                           np.random.default_rng(args.seed))
            got = overlay.fit(water_t, fake, xue=template.xue, scales=(k,), refine=True)
            err = min(abs(got.rotate_deg - angle), 360 - abs(got.rotate_deg - angle))
            control_rows.append({
                "template": template.name,
                "noise": noise,
                "angle_true": angle,
                "angle_found": got.rotate_deg,
                "angle_err": round(err, 1),
                "iou": round(got.iou, 3),
            })
        print(f"{template.name}: IoU {found.iou:.3f}, фон медиана {rows[-1]['bg_median']}, "
              f"перцентиль {rows[-1]['pct']}")

    write_report(Path(args.out), rows, island_rows, control_rows, args)
    if args.json:
        Path(args.json).write_text(json.dumps(
            {"params": {"window_km": args.window_km, "size": args.size,
                        "target_size": args.target_size, "seed": args.seed,
                        "n_background": args.n_background},
             "water": rows, "islands": island_rows, "control": control_rows},
            ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"отчёт: {args.out}")
    return 0


def _count_blobs(mask: np.ndarray) -> int:
    seen = np.zeros_like(mask)
    count = 0
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        count += 1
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
    return count


def write_report(path: Path, rows: list[dict], island_rows: list[dict],
                 control_rows: list[dict], args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Протокол оценки шаблонов",
        "",
        "Что можно и чего нельзя читать из этих чисел — в конце файла.",
        "",
        "## Условия",
        "",
        f"- окно участка: **{args.window_km:g} км** (по масштабу форм, а не 25–50 км);",
        f"- масштаб шаблона в окне: `sqrt(scale_km) / окно`;",
        f"- фон: до {args.n_background} случайных окон того же размера из тех же масок,",
        "  поиск без уточнения (`refine=False`), по каждому шаблону — своё распределение;",
        f"- разрешение расчёта: фон {args.size}², участок {args.target_size}²;",
        f"- повторов и подгонки нет: масштаб берётся из `rules.scale_km`, поворот ищется в сетке 30°.",
        "",
        "## Вода: место в фоне",
        "",
        "| Шаблон | Участок | Форма, км | Масштаб | IoU | Фон: медиана IoU | Фон: 95 % IoU | "
        "Перцентиль IoU | chamfer, px | Фон: медиана chamfer | Перцентиль chamfer |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['template']} | {r['place']} | {r['form_km']} | {r['scale']} | "
                     f"**{r['iou']}** | {r['bg_median']} | {r['bg_p95']} | "
                     f"**{r['pct']} %** (n={r['bg_n']}) | {r['chamfer']} | "
                     f"{r['bg_chamfer_median']} | **{r['pct_chamfer']} %** |")

    if island_rows:
        lines += [
            "",
            "## Острова (湖蕩聚砂格: суша внутри воды)",
            "",
            "| Шаблон | Участок | IoU островов | Фон: медиана | Перцентиль | Островов в шаблоне | Островов на участке |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in island_rows:
            lines.append(f"| {r['template']} | {r['place']} | **{r['iou']}** | {r['bg_median']} | "
                         f"{r['pct']} % (n={r['bg_n']}) | {r['islands_template']} | "
                         f"{r['islands_site']} |")

    if control_rows:
        lines += [
            "",
            "## Положительный контроль (проверяет поиск, а не форму)",
            "",
            "Из маски шаблона собран «участок»: поворот 25°, масштаб 0,9, сдвиг (9, −6) px и шум.",
            "",
            "| Шаблон | Шум | Поворот задан | Найден | Ошибка | IoU |",
            "|---|---|---|---|---|---|",
        ]
        for r in control_rows:
            lines.append(f"| {r['template']} | {r['noise']:.0%} | {r['angle_true']}° | "
                         f"{r['angle_found']:.0f}° | {r['angle_err']}° | **{r['iou']}** |")

    lines += [
        "",
        "## Как это читать",
        "",
        "- Перцентиль — доля случайных окон, у которых IoU ниже, чем у проверяемого места.",
        "  Перцентиль 50 % означает «как любая гавань»: число ничего не говорит о форме.",
        "- Высокий перцентиль при низком IoU — тоже не победа: если и лучшие 5 % фона дают 0,05,",
        "  то 0,08 — это «чуть лучше пустого места», а не совпадение.",
        "- Сравнивать шаблоны между собой можно только внутри одной строки таблицы (одно место,",
        "  одно окно, один масштаб) — иначе разница меряет окно, а не форму.",
        "- Решение о том, какая форма ближе, остаётся за специалистом: протокол отвечает только",
        "  на вопрос «отличимо ли это число от фона».",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
