"""Het logboek inlezen, ook als de tijdstippen in verschillende notaties staan."""

import json

import pandas as pd

from src import logboek

REGELS = [
    # zoals de /docs-pagina een voorbeeld invult: met milliseconden en een Z
    {
        "timestamp": "2019-08-24T14:15:22.123Z",
        "building_id": 0,
        "tijd": "2026-01-01T10:00:00+00:00",
    },
    {"timestamp": "2016-12-15T14:00:00", "building_id": 1, "tijd": "2026-01-01T10:00:01+00:00"},
    {
        "timestamp": "2016-12-15T09:00:00+01:00",
        "building_id": 2,
        "tijd": "2026-01-01T10:00:02+00:00",
    },
]


def test_gemengde_tijdstippen_worden_ingelezen(tmp_path):
    pad = tmp_path / "log.jsonl"
    pad.write_text("\n".join(json.dumps(r) for r in REGELS) + "\n", encoding="utf-8")

    log = logboek.lees(pad)

    assert pd.api.types.is_datetime64_any_dtype(log["timestamp"])
    # de tijdzone wordt weggelaten: het uur is het uur zoals het opgegeven werd
    assert list(log["timestamp"].dt.hour) == [14, 14, 9]
    assert len(log) == 3


def test_leeg_of_ontbrekend_logboek_geeft_een_lege_tabel(tmp_path):
    assert logboek.lees(tmp_path / "bestaat_niet.jsonl").empty
    (tmp_path / "leeg.jsonl").write_text("", encoding="utf-8")
    assert logboek.lees(tmp_path / "leeg.jsonl").empty
