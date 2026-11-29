#!/usr/bin/env python3
"""Пересчитать `mask.png` и `drawing.svg` всех шаблонов из их `graph.json`.

Запускать после правки `graph.json`/`meta.yaml`:

    python scripts/make_templates.py

Единственный источник формы — `graph.json` (см. `waterdragon/render.py`): маска и рисунок
пересчитываются, руками не правятся. Чужие перерисовки не трассируются.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from waterdragon.render import build_all  # noqa: E402


def main() -> int:
    built = build_all(ROOT)
    for name in built:
        print(f"{name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
