# Маски протокола (10 м)

Маски воды для протокола оценки: сюда кладутся `water_mask.tif` и `silhouette.json` из
`geosite silhouette`, чтобы числа в `docs/evaluation.md` можно было перепроверить, а не
переснимать (OSM и WorldCover меняются). Каталог `out/` в `vector-geo-site` в git не входит.

| Маска | Окно | Ячейка | Источники | Согласие | Островов | sha256 `water_mask.tif` |
|---|---|---:|---|---:|---:|---|
| `new-york-r5-c10` (40.706, −74.009) | 5 км | 10 м | worldcover:N39W075 + osm | 0,938 | 7 | `ac5ebd145daab5260bd5cf1cbaa131757926d87b0f40dfb2b880f5e00cc3be99` |
| `xihu-r5-c10` (30.24621, 120.13900) | 5 км | 10 м | worldcover:N30E120 + osm | 0,956 | 19 | `39956de15110e3d7670316b8d06b53cf5a1c8113bd367d25d7ad9997129cb061` |
| `qiandao-r10-c10` (29.5694, 119.0700), фон | 10 км | 10 м | worldcover:N27E117 + osm | 0,949 | 119 | `c80a391e8e7ccc86cf4e14d1d3774ea34f6897eba6f49bdc754d6cc212b2cd3a` |
| `taihu-r10-c10` (31.2389, 120.1417), фон | 10 км | 10 м | worldcover:N30E120 + osm | 0,845 | 1 | `8aab2cb2fe724b0da97d8caadb9729ae763cc55ca1f4e0c89bdaaa09ae75fa1b` |
| `xuanwu-r10-c10` (32.0744, 118.7955), фон | 10 км | 10 м | worldcover:N30E117 + osm | 0,969 | 16 | `7baa716255bfd722f4a68546a4581506f6e8246e252b692d634005cb27ff95c7` |

Команды (24.12.2026, ветка `silhouette/osm-auto-small-radii` в `vector-geo-site`, коммит
f0b8d4f, PR #79):

```bash
geosite silhouette "40.706, -74.009" --radius 5 --cell 10 --out out/new-york-r5-c10
geosite silhouette "30.24621, 120.13900" --radius 5 --cell 10 --out out/xihu-r5-c10
geosite silhouette "29.5694, 119.0700" --radius 10 --cell 10 --out out/qiandao-r10-c10
geosite silhouette "31.2389, 120.1417" --radius 10 --cell 10 --out out/taihu-r10-c10
geosite silhouette "32.0744, 118.7955" --radius 10 --cell 10 --out out/xuanwu-r10-c10
```

Три маски `*-r10-c10` (озёра Цяньдао, Тайху, Сюаньу) — фон для пробы текстового масштаба:
окно 6 км в 10-км кольце даёт всего 1–2 окна, поэтому фон набирается из соседних озёр
(больше 20 окон на шаблон).

Без `--osm-file` и без `--offline` вода и контуры моря (`natural=bay`) запрашиваются у
Overpass сами; WorldCover сверкой (`rule: agree_half`). Маски скопированы из `out/` как есть;
`silhouette.json` — сводка команды (CRS, источники, правило, острова, дата).

Проба текстового масштаба (окно 1,4 км) — `scripts/text_scale_probe.py`.
