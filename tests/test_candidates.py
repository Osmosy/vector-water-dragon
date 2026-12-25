"""Кандидаты Gemini: метки, поля, запрет positive, метки шаблонов, слова в протоколе."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from waterdragon import catalog  # noqa: E402


def _example_records() -> list[tuple[Path, dict]]:
    out = []
    for path in sorted((ROOT / "examples").rglob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("source"):
            out.append((path, data))
    return out


def test_gemini_records_are_not_positive():
    """Места от Gemini — кандидаты (`candidate` / `apparent_candidate`), не `positive`."""
    records = _example_records()
    gemini = [(p, d) for p, d in records if "Gemini" in str(d.get("source"))]
    assert len(gemini) == 6, [p.name for p, _ in gemini]
    for path, rec in gemini:
        assert rec.get("label") in {"candidate", "apparent_candidate"}, (path.name, rec.get("label"))
        assert rec.get("label") != "positive", path.name


def test_candidate_records_have_required_fields():
    for path, rec in _example_records():
        if rec.get("label") not in {"candidate", "apparent_candidate"}:
            continue
        assert rec.get("source") == "Gemini 24.12", path.name
        assert rec.get("reason"), path.name
        coords = rec.get("coordinates") or {}
        assert "lat" in coords and "lon" in coords, path.name
        assert "xue" in rec, path.name
        assert rec.get("protocol"), path.name
        if rec["label"] == "candidate":
            assert rec["xue"] and "lat" in rec["xue"] and "lon" in rec["xue"], path.name
        else:
            assert rec["label"] == "apparent_candidate", path.name


def test_t005_compass_mark_and_t002_search_note():
    t5 = catalog.load("T-005").meta
    assert t5["compass_mark"] == "甲寅"
    assert "理氣" in t5["compass_mark_note"]
    assert "в поиске по форме не используется" in t5["compass_mark_note"]
    assert "60–75" in t5["compass_mark_note"]
    t2 = catalog.load("T-002").meta
    assert "одно петляющее русло без дельтового расхождения" in t2["search_note"]
    assert "Петербург — допущение" in t2["search_note"]


def test_candidate_sections_do_not_claim_confirmation():
    """В разделах о кандидатах нет слов «подтверждён» / «подтверждено»."""
    text = (ROOT / "docs" / "evaluation.md").read_text(encoding="utf-8")
    marker = "## Кандидаты Цзяннаня и Венеция"
    assert marker in text
    section = text[text.index(marker):].lower()
    assert not re.search(r"подтверждён|подтверждено", section)


def test_protocol_keeps_two_scales_separate():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "канонический (сотни метров)" in text
    assert "перенос на город (километры)" in text
