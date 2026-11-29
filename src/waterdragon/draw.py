"""
Своя отрисовка шаблонов: маска воды, SVG-рисунок, проверка схемы.

Шаблоны рисуются по структурному описанию формы (узлы, рукава, правила масштаба), а не
трассируются с чужих перерисовок. Классическое издание 水龍經 пока не отсканировано, поэтому
`meta.yaml` у каждого шаблона содержит `verified_against_scan: false` — до сверки со сканом
рисунок считается рабочей схемой, а не иллюстрацией из книги.
"""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path

import numpy as np

SIZE = 512


def _grid(size: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    xs = (np.arange(size) + 0.5) / size
    ys = (np.arange(size) + 0.5) / size
    return np.meshgrid(xs, ys)


def _band(px: np.ndarray, py: np.ndarray, points, width: float) -> np.ndarray:
    """Вода — там, где расстояние до ломаной меньше половины ширины (координаты 0..1)."""
    best = np.full(px.shape, np.inf)
    for i in range(len(points) - 1):
        x0, y0 = points[i]
        x1, y1 = points[i + 1]
        dx, dy = x1 - x0, y1 - y0
        seg2 = dx * dx + dy * dy
        if seg2 == 0:
            dist = np.hypot(px - x0, py - y0)
        else:
            t = np.clip(((px - x0) * dx + (py - y0) * dy) / seg2, 0.0, 1.0)
            dist = np.hypot(px - (x0 + t * dx), py - (y0 + t * dy))
        best = np.minimum(best, dist)
    return best <= width / 2.0


def _blob(px: np.ndarray, py: np.ndarray, cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
    return ((px - cx) / rx) ** 2 + ((py - cy) / ry) ** 2 <= 1.0


def _quadratic(p0, p1, p2, steps: int = 24) -> list[tuple[float, float]]:
    out = []
    for i in range(steps + 1):
        t = i / steps
        x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0]
        y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1]
        out.append((x, y))
    return out


def t001_mask(size: int = SIZE) -> np.ndarray:
    """T-001 «Жемчужное ожерелье»: русло делится, охватывает цепочку островов, выход в море."""
    px, py = _grid(size)
    water = np.zeros((size, size), dtype=bool)
    # Одно русло, которое делится и обнимает жемчужины: центральный проход + два рукава.
    water |= _band(px, py, [(0.5, -0.05), (0.5, 0.22)], 0.20)          # исток
    water |= _band(px, py, [(0.5, 0.20), (0.5, 0.80)], 0.22)           # проход между жемчужинами
    water |= _band(px, py, _quadratic((0.5, 0.20), (0.24, 0.32), (0.28, 0.60)), 0.10)
    water |= _band(px, py, _quadratic((0.5, 0.20), (0.76, 0.32), (0.72, 0.60)), 0.10)
    water |= _band(px, py, _quadratic((0.28, 0.60), (0.32, 0.74), (0.5, 0.80)), 0.10)
    water |= _band(px, py, _quadratic((0.72, 0.60), (0.68, 0.74), (0.5, 0.80)), 0.10)
    water |= _band(px, py, [(0.5, 0.78), (0.5, 0.86)], 0.13)           # сужение перед выходом
    water |= _band(px, py, [(0.5, 0.86), (0.5, 1.05)], 0.30)           # расширение и выход
    water |= _blob(px, py, 0.5, 0.97, 0.55, 0.22)                      # море
    land = np.zeros_like(water)
    land |= _blob(px, py, 0.5, 0.35, 0.095, 0.130)                     # главный остров
    land |= _blob(px, py, 0.5, 0.565, 0.055, 0.045)                    # вторая жемчужина
    land |= _blob(px, py, 0.5, 0.700, 0.040, 0.032)                    # третья
    return water & ~land


def t002_mask(size: int = SIZE) -> np.ndarray:
    """T-002 «Извилистая вода, обращённая к залу»: петли истока, вложенные дуги, чаша."""
    px, py = _grid(size)
    water = np.zeros((size, size), dtype=bool)
    meander = []
    for i in range(31):
        t = i / 30.0
        meander.append((0.5 + 0.16 * math.sin(t * math.pi * 3.0), 0.02 + t * 0.36))
    water |= _band(px, py, meander, 0.075)                              # 之/玄: три изгиба
    # внешние дуги: вогнутость к центру (抱)
    water |= _band(px, py, _quadratic((0.5, 0.38), (0.10, 0.52), (0.42, 0.80)), 0.085)
    water |= _band(px, py, _quadratic((0.5, 0.38), (0.90, 0.52), (0.58, 0.80)), 0.085)
    # внутренние дуги
    water |= _band(px, py, _quadratic((0.5, 0.42), (0.26, 0.56), (0.46, 0.78)), 0.065)
    water |= _band(px, py, _quadratic((0.5, 0.42), (0.74, 0.56), (0.54, 0.78)), 0.065)
    # чаша стока напротив истока
    water |= _band(px, py, [(0.42, 0.80), (0.50, 0.90), (0.58, 0.80)], 0.20)
    water |= _blob(px, py, 0.5, 0.92, 0.30, 0.14)
    land = _blob(px, py, 0.5, 0.60, 0.075, 0.075)                       # зал: круглый остров
    return water & ~land


TEMPLATES = {
    "T-001": {"mask": t001_mask, "xue": (0.5, 0.490), "scale_km": [10.0, 30.0]},
    "T-002": {"mask": t002_mask, "xue": (0.5, 0.60), "scale_km": [5.0, 25.0]},
}


def write_mask(path: Path, mask: np.ndarray) -> None:
    from PIL import Image

    Image.fromarray((mask * 255).astype("uint8"), mode="L").save(path)


def write_svg(path: Path, mask: np.ndarray, *, title: str, xue: tuple[float, float],
              arrow_from: tuple[float, float] = (0.5, 0.02),
              arrow_to: tuple[float, float] = (0.5, 0.97)) -> None:
    """SVG схемы: вода тёмным, суша светлым, 穴 и стрелка «исток → сток»."""
    from PIL import Image

    img = Image.fromarray(np.where(mask, 25, 244).astype("uint8"), mode="L").convert("RGB")
    palette = np.array([[244, 239, 226], [18, 48, 79]], dtype="uint8")
    rgb = palette[(mask).astype("uint8")]
    img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    size = 512
    x_xue, y_xue = xue[0] * size, xue[1] * size
    ax0, ay0 = arrow_from[0] * size, arrow_from[1] * size
    ax1, ay1 = arrow_to[0] * size, arrow_to[1] * size
    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
     width="{size}" height="{size + 60}" viewBox="0 0 {size} {size + 60}">
  <rect width="100%" height="100%" fill="#f4efe2"/>
  <image x="0" y="0" width="{size}" height="{size}" xlink:href="data:image/png;base64,{b64}"/>
  <defs>
    <marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">
      <path d="M0,0 L0,6 L9,3 z" fill="#b03a2e"/>
    </marker>
  </defs>
  <line x1="{ax0:.1f}" y1="{ay0:.1f}" x2="{ax1:.1f}" y2="{ay1:.1f}" stroke="#b03a2e"
        stroke-width="3" stroke-dasharray="8 6" marker-end="url(#arrow)"/>
  <circle cx="{x_xue:.1f}" cy="{y_xue:.1f}" r="9" fill="none" stroke="#b03a2e" stroke-width="3"/>
  <circle cx="{x_xue:.1f}" cy="{y_xue:.1f}" r="2.5" fill="#b03a2e"/>
  <text x="{x_xue + 14:.1f}" y="{y_xue + 5:.1f}" font-size="18" fill="#b03a2e"
        font-family="DejaVu Sans, sans-serif">穴</text>
  <text x="14" y="{size + 26}" font-size="14" fill="#12304f" font-family="DejaVu Sans, sans-serif">{title}</text>
  <text x="14" y="{size + 46}" font-size="11" fill="#5a5a5a" font-family="DejaVu Sans, sans-serif">
    схема нарисована своим кодом по структурному описанию; скан 水龍經 не сверен</text>
</svg>
'''
    path.write_text(svg, encoding="utf-8")


def build_all(root: Path) -> list[str]:
    """Собрать mask.png и drawing.svg для каждого шаблона каталога."""
    built = []
    for name, spec in TEMPLATES.items():
        folder = root / "templates" / name
        folder.mkdir(parents=True, exist_ok=True)
        mask = spec["mask"]()
        write_mask(folder / "mask.png", mask)
        meta = (folder / "meta.yaml")
        title = name
        if meta.exists():
            import yaml

            data = yaml.safe_load(meta.read_text(encoding="utf-8")) or {}
            title = f"{name} {data.get('name_ru', '')}".strip()
        write_svg(folder / "drawing.svg", mask, title=title, xue=spec["xue"])
        built.append(name)
    return built
