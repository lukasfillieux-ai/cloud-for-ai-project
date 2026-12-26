"""Wat zegt het logboek over de dienst en over de voorspellingen?

python -m src.monitoring                         # het hele logboek
python -m src.monitoring --laatste 200           # enkel de laatste 200 verzoeken
python -m src.monitoring --werkelijk             # ook: hoe goed klopten ze, achteraf

Drie blokken:
- service: hoeveel voorspellingen, en de latency (mediaan en de traagste 5%)
- voorspellingen: hoe ze verdeeld zijn, en of ze nog in verhouding staan tot het recente verbruik
- achteraf: zodra het echte verbruik bekend is, de metrieken uit het scopingdocument
"""

import sys

import numpy as np

from src import logboek
from src.config import laad_config
from src.metrics import cv_rmse, kost_onevenwicht, nmbe, rmsle


def service_samenvatting(log):
    """Aantal voorspellingen en latency, zoals de API ze zelf gemeten heeft (ms)."""
    lat = log["latency_ms"]
    tijd = logboek.naar_tijdstip(log["tijd"])
    return {
        "voorspellingen": int(len(log)),
        "van": str(tijd.min()),
        "tot": str(tijd.max()),
        "latency_p50_ms": float(np.percentile(lat, 50)),
        "latency_p95_ms": float(np.percentile(lat, 95)),
        "latency_max_ms": float(lat.max()),
        "versies": {k: int(v) for k, v in log["versie"].value_counts().items()},
    }


def voorspelling_samenvatting(log):
    """Verdeling van wat het model teruggaf, en de verhouding tot het verbruik van gisteren."""
    p = log["voorspelling_kwh"]
    verhouding = (p / log["lag_24"].replace(0, np.nan)).dropna()
    return {
        "p05_kwh": float(np.percentile(p, 5)),
        "p50_kwh": float(np.percentile(p, 50)),
        "p95_kwh": float(np.percentile(p, 95)),
        "gemiddeld_kwh": float(p.mean()),
        "mediaan_verhouding_tot_lag_24": float(verhouding.median()),
    }


def achteraf(log, werkelijk, kost_fp, kost_fn):
    """De voorspellingen tegenover het echte verbruik, voor de uren waarvan dat al bekend is."""
    log = log.assign(timestamp=logboek.naar_tijdstip(log["timestamp"]))
    m = log.merge(
        werkelijk[["building_id", "timestamp", "meter_reading"]],
        on=["building_id", "timestamp"],
        how="inner",
    )
    if m.empty:
        return {"gematcht": 0}
    y, p = m["meter_reading"].to_numpy(), m["voorspelling_kwh"].to_numpy()
    return {
        "gematcht": int(len(m)),
        "rmsle": rmsle(y, p),
        "cv_rmse_pct": cv_rmse(y, p),
        "nmbe_pct": nmbe(y, p),
        "dekking": float(np.mean(y <= p)),
        "kost_eur": kost_onevenwicht(y, p, kost_fp, kost_fn),
    }


def toon(titel, waarden):
    print(f"\n{titel}")
    for sleutel, w in waarden.items():
        tekst = f"{w:,.2f}" if isinstance(w, float) else str(w)
        print(f"  {sleutel:<32} {tekst}")


def main(argv):
    log = logboek.lees()
    if "--laatste" in argv:
        log = log.tail(int(argv[argv.index("--laatste") + 1]))
    if log.empty:
        print("Het logboek is leeg. Doe eerst een paar voorspellingen.")
        return 0

    toon("Service", service_samenvatting(log))
    toon("Voorspellingen", voorspelling_samenvatting(log))

    if "--werkelijk" in argv:
        from src.data import laad_data

        cfg = laad_config()
        k = cfg["kosten"]
        resultaat = achteraf(log, laad_data(cfg), k["fp_per_kwh"], k["fn_per_kwh"])
        toon("Achteraf, tegen het echte verbruik", resultaat)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
