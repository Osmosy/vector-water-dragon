#!/usr/bin/env python3
"""Проверка шаблонов: граф, метаданные, маска, 穴 на суше.

Запуск из корня репозитория:

    python scripts/check_templates.py

Проверяется то, что нельзя увидеть глазами на картинке:

1. `graph.json` — обязательные ключи, виды узлов и краёв, ссылки краёв на существующие узлы,
   координаты в холсте;
2. `meta.yaml` — шаблон совпадает с каталогом, есть лист первоисточника, признак сверки со сканом
   и ссылка на вырезку;
3. маска **пересчитывается побайтово** из графа: нарисованная руками маска расходится с формой молча;
4. **穴 стоит на суше**, а не в воде, и рядом с водой (в пределах 90 px): для фэншуй это не
   косметика, а смысл точки;
5. `drawing.svg` — разбирается как XML.

Код возврата 1, если есть находки.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from waterdragon.render import (SIZE, edge_mask, island_mask, mask_from_graph,  # noqa: E402
                                template_dirs, xue_is_wet)

NODE_KINDS = {"source", "split", "merge", "island", "pool", "mouth", "bend"}
EDGE_KINDS = {"channel", "arm", "outflow"}
# Вердикты трактата: 吉 — благоприятная, 大吉 — высшая, 暫發 — временный расцвет, 凶 — неблагоприятная;
# unknown — абзац листа ещё не прочитан (тогда оценка не выдумывается).
VERDICT_KINDS = {"吉", "大吉", "暫發", "凶", "unknown"}
MIN_WATER, MAX_WATER = 0.05, 0.70


def _check_graph(graph: dict, name: str) -> list[str]:
    problems: list[str] = []
    for key in ("template", "version", "nodes", "edges", "rules", "xue"):
        if key not in graph:
            problems.append(f"{name}: в graph.json нет ключа «{key}»")
    if problems:
        return problems
    if graph["template"] != name:
        problems.append(f"{name}: template в графе — {graph['template']}")

    ids = set()
    for node in graph["nodes"]:
        nid = node.get("id")
        ids.add(nid)
        if node.get("kind") not in NODE_KINDS:
            problems.append(f"{name}: узел {nid} с незнакомым видом {node.get('kind')!r}")
        for axis in ("x", "y"):
            value = node.get(axis)
            if not isinstance(value, (int, float)) or not -0.05 <= value <= 1.05:
                problems.append(f"{name}: узел {nid} — {axis} вне холста ({value})")
        if node.get("kind") == "island" and ("rx" not in node or "ry" not in node):
            problems.append(f"{name}: остров {nid} без rx/ry")
        if node.get("kind") == "pool" and ("rx" not in node or "ry" not in node):
            problems.append(f"{name}: расширение {nid} без rx/ry")

    for edge in graph["edges"]:
        if edge.get("kind") not in EDGE_KINDS:
            problems.append(f"{name}: край {edge.get('from')}→{edge.get('to')} с видом "
                            f"{edge.get('kind')!r}")
        for side in ("from", "to"):
            if edge.get(side) not in ids:
                problems.append(f"{name}: край ссылается на несуществующий узел {edge.get(side)}")
        width = edge.get("width", 0.05)
        if not 0.0 < width <= 0.5:
            problems.append(f"{name}: край {edge.get('from')}→{edge.get('to')} с шириной {width}")

    xue = graph["xue"]
    for axis in ("x", "y"):
        if not 0.0 < xue.get(axis, -1) < 1.0:
            problems.append(f"{name}: 穴 вне холста ({axis}={xue.get(axis)})")
    if not xue.get("anchor"):
        problems.append(f"{name}: у 穴 нет привязки (anchor) — непонятно, на чём она стоит")
    if "scale_km" not in graph["rules"]:
        problems.append(f"{name}: в rules нет scale_km")
    return problems


def _check_meta(folder: Path, name: str) -> list[str]:
    problems: list[str] = []
    path = folder / "meta.yaml"
    if not path.exists():
        return [f"{name}: нет meta.yaml"]
    import yaml

    meta = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if meta.get("template") != name:
        problems.append(f"{name}: meta.yaml — template {meta.get('template')}")
    for key in ("name_zh", "name_ru", "scale_km", "meaning"):
        if not meta.get(key):
            problems.append(f"{name}: в meta.yaml нет «{key}»")
    source = meta.get("source") or {}
    for key in ("edition", "leaf", "crop"):
        if not source.get(key):
            problems.append(f"{name}: в meta.source нет «{key}» — не видно, с чего сверено")
    if source.get("verified_against_scan") is not True:
        problems.append(f"{name}: meta.source.verified_against_scan не true — "
                        f"для этого каталога сверка со сканом обязательна")
    verdict = meta.get("verdict") or {}
    if not isinstance(verdict, dict) or not verdict.get("kind"):
        problems.append(f"{name}: в meta.yaml нет verdict.kind — оценка формы трактатом обязательна")
    elif str(verdict.get("kind")) not in VERDICT_KINDS:
        problems.append(f"{name}: verdict.kind {verdict.get('kind')!r} вне {sorted(VERDICT_KINDS)}")
    examples = list(meta.get("examples_positive") or []) + list(meta.get("examples_apparent") or [])
    if not examples and meta.get("examples_status") != "no_example":
        problems.append(f"{name}: нет примеров (examples_positive / examples_apparent) и не "
                        f"указано examples_status: no_example")
    for group in ("examples_positive", "examples_apparent"):
        for i, ex in enumerate(meta.get(group) or []):
            xue = ex.get("xue") or {}
            if not isinstance(xue, dict) or "lat" not in xue or "lon" not in xue:
                problems.append(f"{name}: {group}[{i}] — у xue нет lat/lon")
    return problems


def _check_mask(folder: Path, graph: dict, name: str) -> list[str]:
    problems: list[str] = []
    mask_path = folder / "mask.png"
    if not mask_path.exists():
        return [f"{name}: нет mask.png"]
    from PIL import Image

    mask = np.asarray(Image.open(mask_path).convert("L"))
    if mask.shape != (SIZE, SIZE):
        problems.append(f"{name}: mask.png {mask.shape}, ожидалось ({SIZE}, {SIZE})")
    if set(np.unique(mask)) - {0, 255}:
        problems.append(f"{name}: mask.png не бинарная")
    water = mask > 127
    share = float(water.mean())
    if not MIN_WATER <= share <= MAX_WATER:
        problems.append(f"{name}: доля воды {share:.1%} вне {MIN_WATER:.0%}…{MAX_WATER:.0%}")

    with tempfile.TemporaryDirectory() as tmp:
        fresh = mask_from_graph(graph, SIZE)
        if (fresh * 255).astype("uint8").tobytes() != np.where(water, 255, 0).astype("uint8").tobytes():
            problems.append(f"{name}: mask.png не совпадает с маской из graph.json — "
                            f"пересчитайте scripts/make_templates.py")

    problems += _check_arcs(graph, name)

    if xue_is_wet(graph, water):
        problems.append(f"{name}: 穴 стоит В ВОДЕ — по канону 穴 точка на суше у воды")

    xue = graph["xue"]
    px, py = int(xue["x"] * SIZE), int(xue["y"] * SIZE)
    window = water[max(0, py - 90):py + 91, max(0, px - 90):px + 91]
    if not window.any():
        problems.append(f"{name}: в 90 px от 穴 нет воды — точка оторвана от русла")
    return problems


def _check_arcs(graph: dict, name: str) -> list[str]:
    """Вложенные дуги свободны: не касаются внешнего русла, друг друга и не лежат на суше.

    Правило из ревью: дуги 曲水朝堂格 — отдельные открытые «скобки» с вогнутостью к центру.
    Приваренная к руслу дуга превращает объятие в решётку, и поиск начинает искать перемычки.
    """
    cfg = (graph.get("rules") or {}).get("arcs") or {}
    if not cfg.get("independent"):
        return []
    problems: list[str] = []
    channel_edges = [e for e in graph["edges"] if not e.get("independent")]
    arc_edges = [e for e in graph["edges"] if e.get("independent")]
    if not arc_edges:
        problems.append(f"{name}: rules.arcs.independent указан, а независимых дуг нет")
        return problems
    main = mask_from_graph({**graph, "edges": channel_edges}, SIZE)
    land = island_mask(graph, SIZE)
    arc_masks = [(e, edge_mask(graph, e, SIZE)) for e in arc_edges]
    for edge, mask in arc_masks:
        tag = f"{edge['from']}→{edge['to']}"
        if cfg.get("must_not_touch_channel") and (mask & main).any():
            problems.append(f"{name}: дуга {tag} касается внешнего русла — это перемычка, а не объятие")
        if (mask & land).any():
            problems.append(f"{name}: дуга {tag} лежит на суше острова")
    if cfg.get("must_not_touch_each_other"):
        for i in range(len(arc_masks)):
            for j in range(i + 1, len(arc_masks)):
                if (arc_masks[i][1] & arc_masks[j][1]).any():
                    problems.append(f"{name}: дуги {arc_masks[i][0]['from']} и "
                                    f"{arc_masks[j][0]['from']} касаются друг друга")
    return problems


def _check_svg(folder: Path, name: str) -> list[str]:
    import xml.etree.ElementTree as ET

    path = folder / "drawing.svg"
    if not path.exists():
        return [f"{name}: нет drawing.svg"]
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        return [f"{name}: drawing.svg не разбирается ({exc})"]
    if not root.tag.endswith("svg"):
        return [f"{name}: drawing.svg — корень {root.tag}"]
    return []


def main() -> int:
    problems: list[str] = []
    folders = template_dirs(ROOT)
    if not folders:
        print("шаблонов нет")
        return 1
    for folder in folders:
        name = folder.name
        graph_path = folder / "graph.json"
        found: list[str] = []
        try:
            graph = json.loads(graph_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"{name}: graph.json не читается ({exc})")
            print(f"{name}: ошибка чтения")
            continue
        found += _check_graph(graph, name)
        found += _check_meta(folder, name)
        found += _check_mask(folder, graph, name)
        found += _check_svg(folder, name)
        print(f"{name}: {'ок' if not found else f'проблем {len(found)}'}")
        problems += found
    if problems:
        print()
        for item in problems:
            print(" -", item)
        return 1
    print(f"\nвсего шаблонов: {len(folders)}, проблем нет")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
