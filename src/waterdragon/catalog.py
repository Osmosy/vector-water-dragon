"""Каталог шаблонов: чтение, проверка схемы, маски и рисунки.

Проверка идёт по правилам, описанным в `schema/graph.schema.json`; полноценного `jsonschema`
в зависимостях нет, и вместо тихой подстановки валидатор называет каждое нарушение с путём.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

REQUIRED_NODES = {"id", "kind", "x", "y"}
NODE_KINDS = {"source", "split", "merge", "island", "pool", "mouth", "bend"}
EDGE_KINDS = {"channel", "arm", "outflow"}


@dataclass
class Template:
    name: str
    folder: Path
    graph: dict
    meta: dict

    @property
    def scale_km(self) -> tuple[float, float]:
        span = (self.graph.get("rules") or {}).get("scale_km") or [1.0, 10.0]
        return float(span[0]), float(span[1])

    @property
    def xue(self) -> tuple[float, float]:
        point = self.graph.get("xue") or {}
        return float(point.get("x", 0.5)), float(point.get("y", 0.5))

    @property
    def scale_text_km(self) -> tuple[float, float] | None:
        """Масштаб самой формы по тексту трактата (сотни метров); None — не задан."""
        span = (self.graph.get("rules") or {}).get("scale_text_km")
        if not span:
            return None
        return float(span[0]), float(span[1])

    @property
    def mask_path(self) -> Path:
        return self.folder / "mask.png"

    @property
    def drawing_path(self) -> Path:
        return self.folder / "drawing.svg"


def validate_graph(graph: dict) -> list[str]:
    """Проверить graph.json по схеме; вернуть список нарушений (пустой — всё в порядке)."""
    errors: list[str] = []
    for key in ("template", "version", "nodes", "edges", "rules", "xue"):
        if key not in graph:
            errors.append(f"{key}: обязательное поле отсутствует")
    name = graph.get("template") or ""
    # T-001 — форма; T-001b — второй вариант той же формы (кандидат «б»). Отдельный номер
    # заводить нельзя: два графа одной формы иначе выглядят как две разные формы.
    if not re.fullmatch(r"T-\d{3}[a-z]?", name):
        errors.append(f"template: ожидается T-xxx или T-xxxb, пришло {name!r}")

    nodes = graph.get("nodes") or []
    ids = set()
    for i, node in enumerate(nodes):
        missing = REQUIRED_NODES - set(node)
        if missing:
            errors.append(f"nodes[{i}]: нет полей {sorted(missing)}")
        if node.get("kind") not in NODE_KINDS:
            errors.append(f"nodes[{i}].kind: {node.get('kind')!r} вне {sorted(NODE_KINDS)}")
        for axis in ("x", "y"):
            value = node.get(axis)
            if not isinstance(value, (int, float)) or not -0.2 <= float(value) <= 1.2:
                errors.append(f"nodes[{i}].{axis}: {value!r} вне 0..1")
        if node.get("id") in ids:
            errors.append(f"nodes[{i}].id: повтор {node.get('id')!r}")
        ids.add(node.get("id"))
    if len(nodes) < 3:
        errors.append("nodes: меньше трёх узлов — формы нет")

    for i, edge in enumerate(graph.get("edges") or []):
        for side in ("from", "to"):
            if edge.get(side) not in ids:
                errors.append(f"edges[{i}].{side}: {edge.get(side)!r} не объявлен в nodes")
        if edge.get("kind") not in EDGE_KINDS:
            errors.append(f"edges[{i}].kind: {edge.get('kind')!r} вне {sorted(EDGE_KINDS)}")
        width = edge.get("width", 0.1)
        if not isinstance(width, (int, float)) or not 0.0 < float(width) <= 0.6:
            errors.append(f"edges[{i}].width: {width!r} вне (0, 0.6]")

    rules = graph.get("rules") or {}
    span = rules.get("scale_km")
    if not (isinstance(span, list) and len(span) == 2 and float(span[0]) < float(span[1])):
        errors.append("rules.scale_km: нужен возрастающий диапазон [min, max], км")
    if "islands" not in rules:
        errors.append("rules.islands: правило островов обязательно")
    text_span = rules.get("scale_text_km")
    if text_span is not None:
        if not (isinstance(text_span, list) and len(text_span) == 2
                and float(text_span[0]) < float(text_span[1])):
            errors.append("rules.scale_text_km: нужен возрастающий диапазон [min, max], км")
        elif isinstance(span, list) and len(span) == 2 and float(text_span[1]) > float(span[0]):
            errors.append("rules.scale_text_km: текстовый масштаб больше нижней границы "
                          "scale_km — это уже городской перенос")

    xue = graph.get("xue") or {}
    for axis in ("x", "y"):
        value = xue.get(axis)
        if not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
            errors.append(f"xue.{axis}: {value!r} вне 0..1")
    return errors


def load(name: str, *, root: Path | None = None) -> Template:
    base = Path(root or ROOT) / "templates" / name
    if not base.exists():
        raise FileNotFoundError(f"шаблона {name} нет в каталоге {base}")
    graph = json.loads((base / "graph.json").read_text(encoding="utf-8"))
    errors = validate_graph(graph)
    if errors:
        raise ValueError(f"{name}: схема не проходит проверку: " + "; ".join(errors))
    meta_path = base / "meta.yaml"
    meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    for required in ("mask.png", "drawing.svg"):
        if not (base / required).exists():
            raise FileNotFoundError(f"{name}: нет {required} (запусти scripts/make_templates.py)")
    return Template(name=name, folder=base, graph=graph, meta=meta or {})


def all_template_names(root: Path | None = None) -> list[str]:
    base = Path(root or ROOT) / "templates"
    return sorted(p.name for p in base.iterdir() if p.is_dir() and p.name.startswith("T-"))


def all_templates(root: Path | None = None) -> list[Template]:
    base = Path(root or ROOT) / "templates"
    names = sorted(p.name for p in base.iterdir() if p.is_dir() and p.name.startswith("T-"))
    return [load(name, root=root) for name in names]
