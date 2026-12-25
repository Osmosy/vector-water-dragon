# Маски протокола (10 м)

Маски воды для протокола оценки: сюда кладутся `water_mask.tif` и `silhouette.json` из
`geosite silhouette`, чтобы числа в `docs/evaluation.md` можно было перепроверить, а не
переснимать (OSM и WorldCover меняются). Каталог `out/` в `vector-geo-site` в git не входит.

| Маска | Окно | Ячейка | Источники | Согласие | Островов | sha256 `water_mask.tif` |
|---|---|---:|---|---:|---:|---|
| `new-york-r5-c10` (40.706, −74.009) | 5 км | 10 м | worldcover:N39W075 + osm | 0,938 | 7 | `ac5ebd145daab5260bd5cf1cbaa131757926d87b0f40dfb2b880f5e00cc3be99` |
| `xihu-r5-c10` (30.24621, 120.13900) | 5 км | 10 м | worldcover:N30E120 + osm | 0,956 | 19 | `39956de15110e3d7670316b8d06b53cf5a1c8113bd367d25d7ad9997129cb061` |
| `qiandao-r25-c10` (29.5694, 119.0700), фон | 25 км | 10 м | worldcover:N27E117 + osm | 0,985 | 495 | `3c29795417525299e2d32d0990488593884f7098cb964d07858c7dd51f46b3ac` |
| `qiandao-r10-c10` (29.5694, 119.0700), фон | 10 км | 10 м | worldcover:N27E117 + osm | 0,949 | 119 | `c80a391e8e7ccc86cf4e14d1d3774ea34f6897eba6f49bdc754d6cc212b2cd3a` |
| `taihu-r10-c10` (31.2389, 120.1417), фон | 10 км | 10 м | worldcover:N30E120 + osm | 0,845 | 1 | `8aab2cb2fe724b0da97d8caadb9729ae763cc55ca1f4e0c89bdaaa09ae75fa1b` |
| `xuanwu-r10-c10` (32.0744, 118.7955), фон | 10 км | 10 м | worldcover:N30E117 + osm | 0,969 | 16 | `7baa716255bfd722f4a68546a4581506f6e8246e252b692d634005cb27ff95c7` |
| `chaohu-r10-c10` (31.5748, 117.4480), фон | 10 км | 10 м | worldcover:N30E117 + osm | 0,885 | 5 | `5977e349cc17a216470cb8e4fc46f9bd110c01898584d3b882f7233dd58a1789` |
| `hongze-r10-c10` (33.3512, 118.7575), фон | 10 км | 10 м | worldcover:N33E117 + osm | 0,827 | 4 | `2370fd9be89aa2a654952ddf0897748c2fa0e2283775495307e3cf3a336f7156` |
| `zhelin-r10-c10` (29.3127, 115.3522), фон | 10 км | 10 м | worldcover:N27E114 + osm | 0,933 | 100 | `c468008a83d7b8dca014ed1f3fa259243622a887ba9f9cf4ff951638e7259567` |
| `danjiangkou-r10-c10` (32.7415, 111.5981), фон | 10 км | 10 м | worldcover:N30E111 + osm | 0,913 | 17 | `b28fdf785a07abae057a7ddbd0afd2783f1b5a996c44e7b66c8d7fa38885564b` |
| `sanshandao-r5-c10` (31.028, 120.288), кандидат | 5 км | 10 м | worldcover:N30E120 + osm | 0,856 | 5 | `1bfbc0d46158d41ad318756fc346cedc08ad3d7d9acdb7c038800c38696a9142` |
| `tongli-r5-c10` (31.158, 120.720), кандидат | 5 км | 10 м | worldcover:N30E120 + osm | 0,945 | 16 | `f6edbfc18a2b07407869fa2bb8f8ac96fbcfd258d0b983a63c699566f59795b4` |
| `junshandao-r5-c10` (29.366, 113.003), кандидат | 5 км | 10 м | worldcover:N27E111 + osm | 0,784 | 5 | `4332f1c952ea806fb57d4b4cc6ef5c485e3f997ad9c3c032399bd6e42d6b46c6` |
| `venice-r5-c10` (45.437, 12.332), кандидат | 5 км | 10 м | worldcover:N45E012 + osm | 0,868 | 112 | `7ebb4275e86c31a45ad20af87e04432b65ccd1043fbedd7da81c3d995876bf35` |
| `strelka-r5-c10` (56.334, 43.972), Стрелка НН | 5 км | 10 м | worldcover:N54E042 + osm | 0,964 | 12 | `e5ba003bfe985f441ee4bff48b328245dfea9cf50c8a3f825c56cf425797a8ca` |

Команды (24.12.2026, ветка `silhouette/osm-auto-small-radii` в `vector-geo-site`, коммит
f0b8d4f, PR #79):

```bash
geosite silhouette "40.706, -74.009" --radius 5 --cell 10 --out out/new-york-r5-c10
geosite silhouette "30.24621, 120.13900" --radius 5 --cell 10 --out out/xihu-r5-c10
geosite silhouette "29.5694, 119.0700" --radius 10 --cell 10 --out out/qiandao-r10-c10
geosite silhouette "31.2389, 120.1417" --radius 10 --cell 10 --out out/taihu-r10-c10
geosite silhouette "32.0744, 118.7955" --radius 10 --cell 10 --out out/xuanwu-r10-c10
geosite silhouette "29.5694, 119.0700" --radius 25 --cell 10 --out out/qiandao-r25-c10
geosite silhouette "31.5748, 117.4480" --radius 10 --cell 10 --out out/chaohu-r10-c10
geosite silhouette "33.3512, 118.7575" --radius 10 --cell 10 --out out/hongze-r10-c10
geosite silhouette "29.3127, 115.3522" --radius 10 --cell 10 --out out/zhelin-r10-c10
geosite silhouette "32.7415, 111.5981" --radius 10 --cell 10 --out out/danjiangkou-r10-c10
```

Кандидаты и Стрелка (25.12.2026, `vector-geo-site` main `454149e`, PR #81):

```bash
geosite silhouette "31.028, 120.288" --radius 5 --cell 10 --out out/sanshandao-r5-c10
geosite silhouette "31.158, 120.720" --radius 5 --cell 10 --out out/tongli-r5-c10
geosite silhouette "29.366, 113.003" --radius 5 --cell 10 --out out/junshandao-r5-c10
geosite silhouette "45.437, 12.332" --radius 5 --cell 10 --out out/venice-r5-c10
geosite silhouette "56.334, 43.972" --radius 5 --cell 10 --out out/strelka-r5-c10
```

Правило сборки всех пяти: ячейка 10 м, источники WorldCover + OSM, `rule: agree_half`
(ячейка — вода, если её подтверждает не меньше половины источников), `primary: agree`; в
`silhouette.json` — `sources_agree`, `islands`, `biggest_island_km2`, CRS. Венеция: вода в
маске 79,9 %, проверены открытая лагуна (45.47, 12.36; 45.44, 12.37; 45.405, 12.33) и море у
Лидо (45.415, 12.395; 45.40, 12.38) — всё вода; источники `worldcover:N45E012` + `osm`,
согласие 0,868. `strelka-r5-c10` — только для справочной доли воды в секторе ±45° у Стрелки
(Г4); маски для измерения формы — четыре кандидата.

Маски-озёра — фон для пробы текстового масштаба: окно 6 км в 10-км кольце даёт 1–2 окна,
поэтому фон набирается из соседних озёр. После добавления Цяньдао r25, Чаоху, Хунцзэ,
Чжэлиня и Даньцзянкоу: островных окон 120 для T-001 (3,4 км) и 62 для T-004 (6,0 км) —
не меньше 60, как требует протокол.

Без `--osm-file` и без `--offline` вода и контуры моря (`natural=bay`) запрашиваются у
Overpass сами; WorldCover сверкой (`rule: agree_half`). Маски скопированы из `out/` как есть;
`silhouette.json` — сводка команды (CRS, источники, правило, острова, дата).

Проба текстового масштаба (окно 1,4 км) — `scripts/text_scale_probe.py`.
