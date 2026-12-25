"""Наложение шаблона на реальную маску воды: подобие, IoU, chamfer, точка 穴.

Поиск идёт в два шага, как в ТЗ: грубый перебор поворота и масштаба с поиском сдвига через
кросс-корреляцию (FFT), затем уточнение лучших вариантов мелкой сеткой. Оценка — IoU маски
воды и chamfer между границами; веса оставлены равными и подбираются специалистом позже.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Fit:
    rotate_deg: float
    scale: float
    shift_x: float
    shift_y: float
    iou: float
    chamfer_px: float
    xue_xy: tuple[float, float] = field(default=(0.0, 0.0))

    def as_dict(self) -> dict:
        return {"rotate_deg": round(self.rotate_deg, 1), "scale": round(self.scale, 3),
                "shift_px": [round(self.shift_x, 1), round(self.shift_y, 1)],
                "iou": round(self.iou, 3), "chamfer_px": round(self.chamfer_px, 2),
                "xue_px": [round(self.xue_xy[0], 1), round(self.xue_xy[1], 1)]}


def load_mask(path: Path, size: int = 256) -> np.ndarray:
    """Маска воды 0/1 из GeoTIFF `geosite silhouette` или из PNG шаблона (0/255)."""
    from PIL import Image

    img = Image.open(path).convert("L")
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(img)
    # water_mask.tif хранит 0/1, mask.png — 0/255: порог по 127 обнулял бы половину источников
    limit = 127 if arr.max() > 1 else 0
    return (arr > limit).astype(bool)


def _rotate_zoom(mask: np.ndarray, angle_deg: float, scale: float) -> np.ndarray:
    """Поворот и масштаб шаблона вокруг центра: ближайшее соседнее значение, без сглаживания."""
    size = mask.shape[0]
    centre = (size - 1) / 2.0
    theta = math.radians(angle_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    ys, xs = np.mgrid[0:size, 0:size]
    dx = xs - centre
    dy = ys - centre
    # обратный пересчёт: из координат картинки в координаты шаблона
    sx = (cos_t * dx + sin_t * dy) / scale + centre
    sy = (-sin_t * dx + cos_t * dy) / scale + centre
    inb = (sx >= 0) & (sx < size) & (sy >= 0) & (sy < size)
    out = np.zeros_like(mask)
    out[inb] = mask[np.clip(sy[inb].astype(int), 0, size - 1),
                    np.clip(sx[inb].astype(int), 0, size - 1)]
    return out


def _best_shift(template: np.ndarray, target: np.ndarray) -> tuple[float, float, float]:
    """Сдвиг по кросс-корреляции (FFT): максимизируется пересечение при данном повороте."""
    size = template.shape[0]
    a = np.fft.rfft2(template.astype(np.float32), s=(2 * size, 2 * size))
    b = np.fft.rfft2(target.astype(np.float32), s=(2 * size, 2 * size))
    corr = np.fft.irfft2(a * np.conj(b), s=(2 * size, 2 * size))
    best = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy, dx = best
    if dy > size:
        dy -= 2 * size
    if dx > size:
        dx -= 2 * size
    # знак: корреляция говорит, насколько сдвинут шаблон относительно участка; чтобы его
    # наложить, сдвигать надо в обратную сторону — проверено на диске, сдвинутом на (10, 5)
    return float(-dx), float(-dy), float(corr[best])


def _shift_mask(mask: np.ndarray, dx: float, dy: float) -> np.ndarray:
    size = mask.shape[0]
    ys, xs = np.mgrid[0:size, 0:size]
    sx = np.clip((xs - dx).astype(int), 0, size - 1)
    sy = np.clip((ys - dy).astype(int), 0, size - 1)
    inside = (xs - dx >= 0) & (xs - dx < size) & (ys - dy >= 0) & (ys - dy < size)
    out = np.zeros_like(mask)
    out[inside] = mask[sy[inside], sx[inside]]
    return out


def _distance_to(mask: np.ndarray) -> np.ndarray:
    """Расстояние до маски в ячейках (4-связность) волновым фронтом на numpy.

    Прежняя версия обходила очередь на чистом Python и на окне 256² стоила секунды; фронт
    даёт то же самое расстояние (шаг = 1 ячейка) за десятки миллисекунд, что важно для
    протокола оценки, где считаются сотни наложений.
    """
    dist = np.where(mask, 0, -1).astype(np.int32)
    frontier = mask.copy()
    step = 0
    while frontier.any():
        step += 1
        nxt = np.zeros_like(mask)
        nxt[1:, :] |= frontier[:-1, :]
        nxt[:-1, :] |= frontier[1:, :]
        nxt[:, 1:] |= frontier[:, :-1]
        nxt[:, :-1] |= frontier[:, 1:]
        nxt &= dist < 0
        dist[nxt] = step
        frontier = nxt
    dist[dist < 0] = 10 ** 6
    return dist.astype(np.float64)


def _convex_hull(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Выпуклая оболочка точек (монотонная цепочка Эндрю)."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[int, int]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[int, int]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def hull_mask(mask: np.ndarray, pad: float = 0.07) -> np.ndarray:
    """Выпуклая оболочка маски, расширенная на `pad` доли линейного размера.

    За краем рисунка трактат ничего не говорит: это «неизвестно», а не суша. Поэтому IoU и
    chamfer считаются только внутри оболочки шаблона (запас 5–10 %), а не по всему окну —
    иначе открытое озеро (окно 92 % воды) упирает IoU в долю воды в окне, а не в форму.
    """
    from PIL import Image, ImageDraw

    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return np.zeros(mask.shape, dtype=bool)
    hull = _convex_hull(list(zip(xs.tolist(), ys.tolist())))
    if len(hull) < 3:
        return mask.copy()
    cx = sum(p[0] for p in hull) / len(hull)
    cy = sum(p[1] for p in hull) / len(hull)
    k = 1.0 + pad
    poly = [(cx + (x - cx) * k, cy + (y - cy) * k) for x, y in hull]
    img = Image.new("L", (mask.shape[1], mask.shape[0]), 0)
    ImageDraw.Draw(img).polygon(poly, fill=255)
    return np.asarray(img) > 0


def _iou(template: np.ndarray, target: np.ndarray,
         within: np.ndarray | None = None) -> float:
    if within is not None:
        template = template & within
        target = target & within
    inter = np.logical_and(template, target).sum()
    union = np.logical_or(template, target).sum()
    return float(inter / union) if union else 0.0


def metrics(template: np.ndarray, target: np.ndarray,
            within: np.ndarray | None = None) -> tuple[float, float]:
    """IoU и chamfer; `within` — область сравнения (оболочка шаблона), вне неё не смотрим."""
    if within is not None:
        template = template & within
        target = target & within
    inter = np.logical_and(template, target).sum()
    union = np.logical_or(template, target).sum()
    iou = float(inter / union) if union else 0.0
    edge_t = template & ~_erode(template)
    edge_s = target & ~_erode(target)
    if not edge_t.any() or not edge_s.any():
        return iou, float("inf")
    d_s = _distance_to(edge_s)
    d_t = _distance_to(edge_t)
    chamfer = float(d_s[edge_t].mean() + d_t[edge_s].mean()) / 2.0
    return iou, chamfer


def _erode(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    out[1:, :] &= mask[:-1, :]
    out[:-1, :] &= mask[1:, :]
    out[:, 1:] &= mask[:, :-1]
    out[:, :-1] &= mask[:, 1:]
    return out


def fit(template_mask: np.ndarray, site_mask: np.ndarray, *, xue: tuple[float, float],
        angle_step: float = 30.0, scales=(0.6, 0.8, 1.0, 1.2, 1.4), top: int = 3,
        shift_limit: float = 0.35, anchor_xue: bool = False, refine: bool = True,
        within: np.ndarray | None = None) -> Fit:
    """Найти лучшее подобие шаблона к маске участка и вернуть оценку с точкой 穴.

    `within` — маска области сравнения в координатах шаблона (обычно `hull_mask(template)`):
    поворачивается и сдвигается вместе с шаблоном; пиксели вне неё не входят ни в IoU, ни в
    chamfer (и у фона тоже). `None` — сравнение по всему окну, как раньше.

    Два режима:

    - `anchor_xue=False` — свободный поиск: сдвиг ищется кросс-корреляцией, поворот и масштаб
      перебираются. Это ступень 2 поиска по миру;
    - `anchor_xue=True` — точка 穴 закреплена (вариант Claude 23.12.2026): она ставится в центр окна, и
      свободными остаются только поворот и масштаб. Так проверяется форма вокруг точки, а сдвиг
      не может «увести» ответ в сторону (на Нью-Йорке свободный поиск уезжал на 27 км).

    Оценка во всех режимах — IoU маски воды, а не сырая корреляция: корреляция растёт с площадью
    шаблона и тянет поиск к наибольшему масштабу.
    """
    size = site_mask.shape[0]
    limit = shift_limit * size

    def shift_for(angle: float, scale: float) -> tuple[float, float] | None:
        if not anchor_xue:
            return None
        probe = Fit(rotate_deg=angle, scale=scale, shift_x=0.0, shift_y=0.0, iou=0.0,
                    chamfer_px=float("inf"))
        px, py = _transform_point(xue, probe, size)
        return size / 2.0 - px, size / 2.0 - py

    def score(angle: float, scale: float, dx: float, dy: float) -> float | None:
        """IoU без chamfer: поиск перебирает сотни вариантов, а расстояние до границы дорого."""
        if abs(dx) > limit or abs(dy) > limit:
            return None
        rot = _rotate_zoom(template_mask, angle, scale)
        if not rot.any():
            return None
        shifted = _shift_mask(rot, dx, dy)
        if within is None:
            return _iou(shifted, site_mask)
        shifted_within = _shift_mask(_rotate_zoom(within, angle, scale), dx, dy)
        return _iou(shifted, site_mask, shifted_within)

    candidates: list[tuple[float, float, float, float, float]] = []
    for scale in scales:
        for angle in np.arange(0.0, 360.0, angle_step):
            anchored = shift_for(float(angle), float(scale))
            if anchored is None:
                rot = _rotate_zoom(template_mask, float(angle), float(scale))
                if not rot.any():
                    continue
                dx, dy, _score = _best_shift(rot, site_mask)
            else:
                dx, dy = anchored
            # Сдвиг от кросс-корреляции может уехать за предел; обрезаем, а не отбрасываем вариант.
            # Отбрасывание давало падение «ни один вариант не помещается в окно» на пустых
            # фоновых окнах, где пик корреляции приходится на край.
            dx = float(np.clip(dx, -limit, limit))
            dy = float(np.clip(dy, -limit, limit))
            scored = score(float(angle), float(scale), dx, dy)
            if scored is None:
                continue
            candidates.append((scored, float(angle), float(scale), dx, dy))
    candidates.sort(reverse=True)

    best_params: tuple[float, float, float, float, float] | None = None
    # refine=False — только грубая сетка: нужно протоколу оценки, где считаются сотни наложений
    # на фоне, а не одно решающее.
    for _score, angle, scale, dx, dy in (candidates[:top] if refine else candidates[:1]):
        for d_angle in (-10.0, -5.0, 0.0, 5.0, 10.0):
            for d_scale in (-0.05, 0.0, 0.05):
                tries: list[tuple[float, float]] = []
                if anchor_xue:
                    anchored = shift_for(angle + d_angle, scale + d_scale)
                    if anchored:
                        tries.append(anchored)
                else:
                    tries = [(dx + ddx, dy + ddy) for ddx in (-4.0, 0.0, 4.0)
                             for ddy in (-4.0, 0.0, 4.0)]
                for sdx, sdy in tries:
                    scored = score(angle + d_angle, scale + d_scale, sdx, sdy)
                    if scored is None:
                        continue
                    if best_params is None or scored > best_params[0]:
                        best_params = (scored, angle + d_angle, scale + d_scale, sdx, sdy)
    assert best_params is not None, "ни один вариант не помещается в окно: проверь масштабы шаблона"
    _, angle, scale, dx, dy = best_params
    placed = _shift_mask(_rotate_zoom(template_mask, angle, scale), dx, dy)
    placed_within = (None if within is None
                     else _shift_mask(_rotate_zoom(within, angle, scale), dx, dy))
    iou, chamfer = metrics(placed, site_mask, within=placed_within)
    best = Fit(rotate_deg=angle, scale=scale, shift_x=dx, shift_y=dy, iou=iou,
               chamfer_px=chamfer)
    best.xue_xy = _transform_point(xue, best, size)
    return best


def _transform_point(point: tuple[float, float], fit_: Fit, size: int) -> tuple[float, float]:
    """Точка 穴 из координат шаблона (0..1) в координаты окна участка (пиксели)."""
    centre = (size - 1) / 2.0
    px = point[0] * size - centre
    py = point[1] * size - centre
    theta = math.radians(fit_.rotate_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    sx = (cos_t * px + sin_t * py) * fit_.scale
    sy = (-sin_t * px + cos_t * py) * fit_.scale
    return sx + centre + fit_.shift_x, sy + centre + fit_.shift_y


def pixel_to_lonlat(tif_path: Path, xy: tuple[float, float],
                    grid: int = 256) -> tuple[float, float] | None:
    """Пиксель рабочей сетки (`grid`×`grid`) → градусы.

    Наложение считается на сжатой сетке, а GeoTIFF хранит 1667×1667: без пересчёта масштаба
    точка уезжает на полокна (на Нью-Йорке выходило 25 км вместо центра).
    """
    import rasterio
    from pyproj import Transformer

    try:
        with rasterio.open(tif_path) as ds:
            scale = ds.width / float(grid)
            x, y = ds.xy(xy[1] * scale, xy[0] * scale)
            crs = ds.crs
    except Exception:      # noqa: BLE001
        return None
    if crs is None:
        return None
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
    return float(lon), float(lat)
