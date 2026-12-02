#!/usr/bin/env bash
# Полный прогон протокола: 20 фоновых акваторий по миру, окно по масштабу формы.
# Маски: geosite silhouette --radius 50 --out DIR -- "<lat,lon>"   (минус без «--» argparse
# считает флагом и падает с «required: place» — на этом сорвались Сидней и Буэнос-Айрес).
# Берутся только маски, ближе 20 км к примеру не лежащие (исключение считает evaluate.py).
set -euo pipefail
cd "$HOME/projects/vector-water-dragon"
PY="$HOME/projects/vector-geo-site/.venv/bin/python"
SPB="$HOME/projects/vector-geo-site/examples/silhouette/st-petersburg/water_mask.tif"

exec "$PY" scripts/evaluate.py \
  --out docs/evaluation.md --json docs/evaluation.json \
  --island-image docs/islands-new-york.png \
  --size 320 --n-background 60 --window-factor 1.4 --exclude-km 20 \
  --example "new-york:/tmp/sil-ny/water_mask.tif:40.706,-74.009" \
  --example "st-petersburg:$SPB:59.944,30.306" \
  --example "astana:/tmp/sil-astana/water_mask.tif:51.1694,71.4491" \
  --place "hamburg:/tmp/bg/hamburg/water_mask.tif:53.545,9.98" \
  --place "shanghai:/tmp/bg/shanghai/water_mask.tif:31.23,121.47" \
  --place "guangzhou:/tmp/bg/guangzhou/water_mask.tif:23.10,113.32" \
  --place "bangkok:/tmp/bg/bangkok/water_mask.tif:13.72,100.52" \
  --place "kolkata:/tmp/bg/kolkata/water_mask.tif:22.57,88.36" \
  --place "dhaka:/tmp/bg/dhaka/water_mask.tif:23.71,90.41" \
  --place "cairo:/tmp/bg/cairo/water_mask.tif:30.05,31.23" \
  --place "baghdad:/tmp/bg/baghdad/water_mask.tif:33.31,44.36" \
  --place "istanbul:/tmp/bg/istanbul/water_mask.tif:41.01,28.97" \
  --place "venice:/tmp/bg/venice/water_mask.tif:45.44,12.33" \
  --place "amsterdam:/tmp/bg/amsterdam/water_mask.tif:52.37,4.90" \
  --place "san-francisco:/tmp/bg/san-francisco/water_mask.tif:37.79,-122.39" \
  --place "new-orleans:/tmp/bg/new-orleans/water_mask.tif:29.95,-90.06" \
  --place "lagos:/tmp/bg/lagos/water_mask.tif:6.45,3.39" \
  --place "seoul:/tmp/bg/seoul/water_mask.tif:37.53,126.99" \
  --place "tokyo:/tmp/bg/tokyo/water_mask.tif:35.65,139.76" \
  --place "vancouver:/tmp/bg/vancouver/water_mask.tif:49.28,-123.12" \
  --place "mumbai:/tmp/bg/mumbai/water_mask.tif:19.05,72.84" \
  --place "sydney:/tmp/bg/sydney/water_mask.tif:-33.86,151.21" \
  --place "buenos-aires:/tmp/bg/buenos-aires/water_mask.tif:-34.60,-58.38"
