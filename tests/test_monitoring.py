"""De samenvatting van het logboek: service, voorspellingen, en achteraf."""

import numpy as np
import pandas as pd
import pytest

from src.monitoring import achteraf, service_samenvatting, voorspelling_samenvatting


def log_van(latencies):
    n = len(latencies)
    return pd.DataFrame(
        {
            "tijd": pd.date_range("2016-12-15", periods=n, freq="min").astype(str),
            "versie": ["abc"] * n,
            "latency_ms": latencies,
            "voorspelling_kwh": np.linspace(100, 500, n),
            "lag_24": np.full(n, 200.0),
        }
    )


def test_latency_mediaan_en_traagste_vijf_procent():
    s = service_samenvatting(log_van(list(range(1, 101))))  # 1 tot 100 ms
    assert s["voorspellingen"] == 100
    assert s["latency_p50_ms"] == pytest.approx(50.5)
    assert s["latency_p95_ms"] == pytest.approx(95.05)
    assert s["latency_max_ms"] == 100
    assert s["versies"] == {"abc": 100}


def test_voorspellingsverdeling_en_verhouding_tot_gisteren():
    s = voorspelling_samenvatting(log_van([1.0] * 101))
    assert s["p50_kwh"] == pytest.approx(300)
    assert s["mediaan_verhouding_tot_lag_24"] == pytest.approx(1.5)


def test_achteraf_vergelijkt_met_het_echte_verbruik():
    uren = pd.date_range("2016-12-15", periods=10, freq="h")
    echt = pd.DataFrame({"building_id": 1, "timestamp": uren, "meter_reading": 100.0})
    log = pd.DataFrame(
        {
            "building_id": 1,
            "timestamp": uren.astype(str),
            "voorspelling_kwh": 110.0,  # steeds 10% te hoog
        }
    )
    r = achteraf(log, echt, kost_fp=0.02, kost_fn=0.06)
    assert r["gematcht"] == 10
    assert r["nmbe_pct"] == pytest.approx(10.0)
    assert r["dekking"] == 1.0
    assert r["kost_eur"] == pytest.approx(10 * 10 * 0.02)  # 10 uur, 10 kWh te veel, 2 cent


def test_achteraf_zonder_overlap_geeft_nul_gematcht():
    echt = pd.DataFrame(
        {"building_id": 1, "timestamp": pd.to_datetime(["2016-01-01"]), "meter_reading": [1.0]}
    )
    log = pd.DataFrame(
        {"building_id": [2], "timestamp": ["2016-12-15 10:00:00"], "voorspelling_kwh": [5.0]}
    )
    assert achteraf(log, echt, 0.02, 0.06) == {"gematcht": 0}
