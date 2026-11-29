"""Шаблон из `graph.json`: маска воды, рисунок и проверки.

Единственный источник формы — `templates/<T-00N>/graph.json`: узлы (острова, расширения, изгибы,
выход), края (участки русла с контрольными точками) и `xue`. Маска и рисунок пересчитываются из
него, руками не правятся: иначе форма и маска расходятся молча, а меряют по маске.

Геометрия в долях холста 0…1, ось Y вниз. Край — квадратичная кривая от узла `from` к `to` с
необязательной контрольной точкой (`control`), поэтому изгибы и вложенные дуги задаются числами,
а не пикселями.
"""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path

import numpy as np

SIZE = 512
WATER_RGB = (18, 48, 79)
LAND_RGB = (244, 239, 226)
XUE_RGB = (176, 58, 46)


def _grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    xs = (np.arange(size) + 0.5) / size
    ys = (np.arange(size) + 0.5) / size
    return np.meshgrid(xs, ys)


def _band(px: np.ndarray, py: np.ndarray, points, width: float) -> np.ndarray:
    """Вода — там, где расстояние до ломаной меньше половины ширины (координаты 0…1)."""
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


def _quadratic(p0, p1, p2, steps: int = 32) -> list[tuple[float, float]]:
    out = []
    for i in range(steps + 1):
        t = i / steps
        x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0]
        y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1]
        out.append((x, y))
    return out


def _chaikin(points: list[tuple[float, float]], iterations: int = 2) -> list[tuple[float, float]]:
    """Сглаживание ломаной: каждая итерация срезает углы (кривая без резких изломов)."""
    pts = points
    for _ in range(iterations):
        out = [pts[0]]
        for i in range(len(pts) - 1):
            (x0, y0), (x1, y1) = pts[i], pts[i + 1]
            out.append((0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1))
            out.append((0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1))
        out.append(pts[-1])
        pts = out
    return pts


def edge_points(edge: dict, nodes: dict[str, dict]) -> list[tuple[float, float]]:
    """Точки края: узел `from` → контрольные точки (`control`) → узел `to`, со сглаживанием.

    Контрольные точки — просто путевые точки русла: так изгибы, дуги и завитки задаются числами,
    а сглаживание делает из ломаной кривую. Ноль контрольных точек — прямой участок.
    """
    start = nodes[edge["from"]]
    end = nodes[edge["to"]]
    pts = [(start["x"], start["y"])]
    pts += [(c[0], c[1]) for c in edge.get("control") or []]
    pts.append((end["x"], end["y"]))
    return pts if len(pts) == 2 else _chaikin(pts)


def mask_from_graph(graph: dict, size: int = SIZE) -> np.ndarray:
    """Маска воды: True — вода. Острова вычитаются, расширения-лопасти добавляются."""
    px, py = _grid(size)
    nodes = {node["id"]: node for node in graph["nodes"]}
    water = np.zeros((size, size), dtype=bool)
    for edge in graph["edges"]:
        width = edge.get("width", 0.05)
        water |= _band(px, py, edge_points(edge, nodes), width)
    for node in graph["nodes"]:
        kind = node["kind"]
        if kind == "pool":
            water |= _blob(px, py, node["x"], node["y"],
                           node.get("rx", 0.06), node.get("ry", 0.05))
    sea = (graph.get("rules") or {}).get("outflow", {}).get("sea")
    if sea:
        water |= _blob(px, py, sea["x"], sea["y"], sea["rx"], sea["ry"])
    land = np.zeros((size, size), dtype=bool)
    for node in graph["nodes"]:
        if node["kind"] == "island":
            land |= _blob(px, py, node["x"], node["y"],
                          node.get("rx", 0.05), node.get("ry", 0.05))
    return water & ~land


def edge_mask(graph: dict, edge: dict, size: int = SIZE) -> np.ndarray:
    """Маска воды одного края: нужна, чтобы проверить, что вложенные дуги ни к чему не приросли."""
    px, py = _grid(size)
    nodes = {node["id"]: node for node in graph["nodes"]}
    return _band(px, py, edge_points(edge, nodes), edge.get("width", 0.05))


def island_mask(graph: dict, size: int = SIZE) -> np.ndarray:
    """Маска суши-островов: нужна проверкам, что дуги и 穴 не залезли на сушу."""
    px, py = _grid(size)
    land = np.zeros((size, size), dtype=bool)
    for node in graph["nodes"]:
        if node["kind"] == "island":
            land |= _blob(px, py, node["x"], node["y"],
                          node.get("rx", 0.05), node.get("ry", 0.05))
    return land


def xue_is_wet(graph: dict, mask: np.ndarray) -> bool:
    """穴 стоит в воде? Тогда шаблон неверен: 穴 — точка на суше."""
    xue = graph["xue"]
    size = mask.shape[0]
    x = min(size - 1, max(0, int(xue["x"] * size)))
    y = min(size - 1, max(0, int(xue["y"] * size)))
    return bool(mask[y, x])


def write_mask(path: Path, mask: np.ndarray) -> None:
    from PIL import Image

    Image.fromarray((mask * 255).astype("uint8"), mode="L").save(path)


def write_drawing(path: Path, mask: np.ndarray, graph: dict, meta: dict | None = None) -> None:
    """SVG: вода тёмным, суша светлым, 穴 кружком, стрелка «исток → сток»."""
    size = mask.shape[0]
    rgb = np.where(mask[..., None], np.array(WATER_RGB), np.array(LAND_RGB)).astype("uint8")
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    meta = meta or {}
    xue = graph["xue"]
    mouth = next((n for n in graph["nodes"] if n["kind"] == "mouth"), None)
    source = next((n for n in graph["nodes"] if n["kind"] == "source"), None)
    guessed = ""
    if meta.get("source", {}).get("verified_against_scan"):
        leaf = meta["source"].get("leaf")
        chapter = meta["source"].get("chapter") or ""
        guessed = f"сверено со сканом: {chapter} лист {leaf}".strip()
    else:
        guessed = "схема по описанию; скан не сверен"
    cx, cy = xue["x"] * size, xue["y"] * size
    arrow = ""
    if source and mouth:
        arrow = (f'<line x1="{source["x"] * size:.1f}" y1="{source["y"] * size:.1f}" '
                 f'x2="{mouth["x"] * size:.1f}" y2="{mouth["y"] * size:.1f}" stroke="#b03a2e" '
                 f'stroke-width="2" stroke-dasharray="7 7" opacity="0.55" '
                 f'marker-end="url(#arrow)"/>')
    title = f'{graph["template"]} {meta.get("name_zh", "")} {meta.get("name_ru", "")}'.strip()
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
  {arrow}
  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="9" fill="none" stroke="#b03a2e" stroke-width="3"/>
  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.5" fill="#b03a2e"/>
  <text x="{cx + 14:.1f}" y="{cy + 5:.1f}" font-size="18" fill="#b03a2e"
        font-family="DejaVu Sans, sans-serif">穴</text>
  <text x="14" y="{size + 26}" font-size="14" fill="#12304f"
        font-family="DejaVu Sans, sans-serif">{title}</text>
  <text x="14" y="{size + 46}" font-size="11" fill="#5a5a5a"
        font-family="DejaVu Sans, sans-serif">{guessed}</text>
</svg>
'''
    path.write_text(svg, encoding="utf-8")


def load_meta(folder: Path) -> dict:
    meta_path = folder / "meta.yaml"
    if not meta_path.exists():
        return {}
    try:
        import yaml
    except ModuleNotFoundError:      # meta читается только для подписи рисунка
        return {}
    return yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}


def build_template(folder: Path, size: int = SIZE) -> dict:
    """Пересчитать mask.png и drawing.svg шаблона из graph.json. Возвращает сводку."""
    folder = Path(folder)
    graph = json.loads((folder / "graph.json").read_text(encoding="utf-8"))
    mask = mask_from_graph(graph, size)
    write_mask(folder / "mask.png", mask)
    write_drawing(folder / "drawing.svg", mask, graph, load_meta(folder))
    return {
        "template": graph["template"],
        "water_share": round(float(mask.mean()), 4),
        "xue_wet": xue_is_wet(graph, mask),
    }


def template_dirs(root: Path) -> list[Path]:
    base = Path(root) / "templates"
    return [d for d in sorted(base.iterdir()) if d.is_dir() and (d / "graph.json").exists()]


def build_all(root: Path, size: int = SIZE) -> list[str]:
    built = []
    for folder in template_dirs(root):
        summary = build_template(folder, size)
        built.append(f'{summary["template"]}: маска {summary["water_share"]:.1%} воды')
    return built
