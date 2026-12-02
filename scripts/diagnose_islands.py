"""Диагностика островов Нью-Йорка: сколько их в маске, какие и где (по центроидам).

Запуск из корня репозитория: `python scripts/diagnose_islands.py`.
Нужна, чтобы «один остров вместо четырёх» объяснялось числами, а не догадкой.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import lonlat_to_pixel, read_water, save_island_image, site_islands  # noqa: E402

TIF = Path("/tmp/sil-ny/water_mask.tif")
LAT, LON = 40.706, -74.009


def _blobs(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    seen = np.zeros_like(mask)
    out = []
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
        out.append(blob)
    return out


water, pixel_m, transform, crs = read_water(TIF)
col0, row0 = lonlat_to_pixel(transform, crs, LON, LAT)
print(f"маска {water.shape}, центр Нью-Йорка в растре: ({col0:.0f}, {row0:.0f})")

for grid, km in ((320, 28.0), (640, 28.0), (256, 12.0)):
    side = int(round(km * 1000.0 / pixel_m))
    h, w = water.shape
    y0 = min(max(int(row0) - side // 2, 0), h - side)
    x0 = min(max(int(col0) - side // 2, 0), w - side)
    crop = water[y0:y0 + side, x0:x0 + side]

    from PIL import Image
    img = Image.fromarray((crop * 255).astype("uint8"), mode="L").resize(
        (grid, grid), Image.Resampling.BILINEAR)
    small = np.asarray(img) > 127
    islands = site_islands(small)
    km_per_px = km / grid

    rows = []
    for blob in _blobs(islands):
        ys = [p[0] for p in blob]
        xs = [p[1] for p in blob]
        col = x0 + (sum(xs) / len(xs)) * side / grid
        row = y0 + (sum(ys) / len(ys)) * side / grid
        a, b, c, d, e, f = transform
        import rasterio.warp
        from rasterio.crs import CRS
        x = c + a * col + b * row
        y = f + d * col + e * row
        lons, lats = rasterio.warp.transform(crs, CRS.from_epsg(4326), [x], [y])
        rows.append((len(blob) * km_per_px ** 2, lats[0], lons[0]))
    rows.sort(reverse=True)

    print(f"\nокно {km:g} км, сетка {grid}², {km_per_px:.3f} км/пиксель, "
          f"порог {4 * km_per_px ** 2:.3f} км²: островов {len(rows)}")
    for area, lat, lon in rows[:8]:
        print(f"  {area:8.3f} км²  {lat:.4f}, {lon:.4f}")

    if grid == 320:
        save_island_image(ROOT / "docs/islands-new-york.png", small, islands,
                          f"T-001 New York: water=blue land=beige islands=red | "
                          f"window {km:g} km | grid {grid} | {len(rows)} islands")
        print("  картинка: docs/islands-new-york.png")
