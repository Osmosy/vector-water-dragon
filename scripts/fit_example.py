#!/usr/bin/env python3
"""Наложить шаблон на маску воды участка и записать результат (V7, ступень 2 поиска).

    python scripts/fit_example.py --template T-001 --mask /tmp/ny/water_mask.tif \
        --at 40.706,-74.009 --xue-expected 40.706,-74.009 --out examples/T-001-new-york

Маска берётся из `vector-geo-site`: `geosite silhouette "<место>" --radius 25 --out DIR`
кладёт `water_mask.tif` (0/1, 30 м, проекция пакета).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from waterdragon import catalog, overlay  # noqa: E402


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371000.0
    p = math.pi / 180.0
    a = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * radius * math.asin(math.sqrt(a))


def _window_km(path: Path) -> float:
    """Поперечник окна в километрах по GeoTIFF: ширина пикселя × число столбцов."""
    import rasterio

    with rasterio.open(path) as ds:
        pixel_m = abs(ds.transform.a)
        return pixel_m * ds.width / 1000.0


def _parse_point(text: str) -> tuple[float, float]:
    lat, lon = (float(v) for v in text.split(","))
    return lat, lon


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--template", required=True)
    ap.add_argument("--mask", required=True, help="water_mask.tif из geosite silhouette")
    ap.add_argument("--at", required=True, help="координаты участка, lat,lon")
    ap.add_argument("--xue-expected", default=None, help="подтверждённая точка 穴, lat,lon")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--free-search", action="store_true",
                    help="искать и сдвиг (ступень 2); по умолчанию 穴 ставится в центр")
    args = ap.parse_args()

    template = catalog.load(args.template)
    template_mask = overlay.load_mask(template.mask_path, size=args.size)
    site_mask = overlay.load_mask(Path(args.mask), size=args.size)
    # Масштаб считается по физике, а не на глаз: шаблон в километрах делим на поперечник окна.
    # Шаблон 0..1 покрывает `km` километров, окно — `window_km`; значит доля окна = km/window_km.
    window_km = _window_km(Path(args.mask))
    km_min, km_max = template.scale_km
    scales = tuple(round(km / window_km, 3) for km in (km_min, (km_min + km_max) / 2, km_max))
    found = overlay.fit(template_mask, site_mask, xue=template.xue, scales=scales,
                        anchor_xue=not args.free_search)

    lon, lat = overlay.pixel_to_lonlat(Path(args.mask), found.xue_xy,
                                       grid=args.size) or (None, None)
    result = {
        "template": args.template,
        "mask": str(args.mask),
        "site": args.at,
        "fit": found.as_dict(),
        "xue_lat": None if lat is None else round(lat, 6),
        "xue_lon": None if lon is None else round(lon, 6),
        "xue_offset_m": None,
    }
    if args.xue_expected and lat is not None:
        elat, elon = _parse_point(args.xue_expected)
        result["xue_expected"] = args.xue_expected
        result["xue_offset_m"] = round(haversine_m(elat, elon, lat, lon), 1)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "fit.json").write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
    (out / "overlay.svg").write_text(_overlay_svg(template_mask, site_mask, found,
                                                  title=f"{args.template} на {args.at}"),
                                     encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("template", "fit", "xue_lat", "xue_lon",
                                             "xue_offset_m")}, ensure_ascii=False))
    return 0


def _overlay_svg(template: "object", site: "object", found, *, title: str) -> str:
    """Силуэт участка, поверх — шаблон полупрозрачным, кружком — куда попала 穴."""
    import numpy as np
    from PIL import Image

    base = np.zeros((*site.shape, 3), dtype="uint8")
    base[:] = (244, 239, 226)
    base[site] = (18, 48, 79)
    # шаблон: красноватый полупрозрачный слой поверх
    over = np.zeros((*template.shape, 3), dtype="uint8")
    over[template] = (176, 58, 46)
    mask = template
    blended = base.copy()
    blended[mask] = (0.55 * base[mask] + 0.45 * over[mask]).astype("uint8")
    img = Image.fromarray(blended, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    size = site.shape[0]
    x, y = found.xue_xy
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
     width="{size}" height="{size + 70}" viewBox="0 0 {size} {size + 70}">
  <rect width="100%" height="100%" fill="#f4efe2"/>
  <image x="0" y="0" width="{size}" height="{size}" xlink:href="data:image/png;base64,{b64}"/>
  <circle cx="{x:.1f}" cy="{y:.1f}" r="8" fill="none" stroke="#7b1fa2" stroke-width="3"/>
  <circle cx="{x:.1f}" cy="{y:.1f}" r="2.5" fill="#7b1fa2"/>
  <text x="12" y="{size + 26}" font-size="14" fill="#12304f"
        font-family="DejaVu Sans, sans-serif">{title}</text>
  <text x="12" y="{size + 46}" font-size="11" fill="#5a5a5a"
        font-family="DejaVu Sans, sans-serif">IoU {found.iou:.2f}, chamfer
    {found.chamfer_px:.1f} px, поворот {found.rotate_deg:.0f}°, масштаб {found.scale:.2f};
    тёмное — вода участка, красное — шаблон, кружок — 穴</text>
</svg>
'''


if __name__ == "__main__":
    raise SystemExit(main())
