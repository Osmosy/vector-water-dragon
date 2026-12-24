# Маски протокола (10 м)

Маски воды для протокола оценки: сюда кладутся `water_mask.tif` и `silhouette.json` из
`geosite silhouette`, чтобы числа в `docs/evaluation.md` можно было перепроверить, а не
переснимать (OSM и WorldCover меняются). Каталог `out/` в `vector-geo-site` в git не входит.

| Маска | Окно | Ячейка | Источники | Согласие | Островов | sha256 `water_mask.tif` |
|---|---|---:|---|---:|---:|---|
| `new-york-r5-c10` (40.706, −74.009) | 5 км | 10 м | worldcover:N39W075 + osm | 0,938 | 7 | `ac5ebd145daab5260bd5cf1cbaa131757926d87b0f40dfb2b880f5e00cc3be99` |
| `xihu-r5-c10` (30.24621, 120.13900) | 5 км | 10 м | worldcover:N30E120 + osm | 0,956 | 19 | `39956de15110e3d7670316b8d06b53cf5a1c8113bd367d25d7ad9997129cb061` |

Команды (24.12.2026, ветка `silhouette/osm-auto-small-radii` в `vector-geo-site`, коммит
f0b8d4f, PR #79):

```bash
geosite silhouette "40.706, -74.009" --radius 5 --cell 10 --out out/new-york-r5-c10
geosite silhouette "30.24621, 120.13900" --radius 5 --cell 10 --out out/xihu-r5-c10
```

Без `--osm-file` и без `--offline` вода и контуры моря (`natural=bay`) запрашиваются у
Overpass сами; WorldCover сверкой (`rule: agree_half`). Маски скопированы из `out/` как есть;
`silhouette.json` — сводка команды (CRS, источники, правило, острова, дата).

Проба текстового масштаба (окно 1,4 км) — `scripts/text_scale_probe.py`.
