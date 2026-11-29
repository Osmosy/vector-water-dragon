#!/usr/bin/env python3
"""Собрать растровые и векторные артефакты шаблонов из структурного описания.

Запускать после правки `graph.json`/`meta.yaml` или кода отрисовки:

    python scripts/make_templates.py

Рисунок делается своим кодом (см. `waterdragon/draw.py`): никакие чужие перерисовки не
трассируются и в каталог не попадают.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from waterdragon.draw import build_all  # noqa: E402


def main() -> int:
    built = build_all(ROOT)
    for name in built:
        print(f"{name}: mask.png и drawing.svg собраны")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
