"""Elke voorspelling bijhouden: wat kwam er binnen, wat ging eruit, hoe snel, welke versie.

Eén regel JSON per verzoek, in `logs/voorspellingen.jsonl` (JSON Lines: aanvullen zonder het
bestand te herschrijven, en pandas leest het in één regel terug).

Elke regel gaat ook naar de standaarduitvoer. Op Render is dat de enige plek waar hij
overleeft: een gratis dienst verliest zijn schijf bij elke deploy, herstart en slaap.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import ROOT

STANDAARD = ROOT / "logs" / "voorspellingen.jsonl"


def pad():
    """Waar het logboek staat. `LOGBOEK` in de omgeving wint, zodat tests elders schrijven."""
    return Path(os.environ.get("LOGBOEK", STANDAARD))


def schrijf(invoer, voorspelling_kwh, latency_ms, versie):
    """Eén verzoek, één regel. Geeft de regel terug, handig om te testen."""
    regel = {
        "tijd": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versie": versie,
        "latency_ms": round(latency_ms, 2),
        "voorspelling_kwh": voorspelling_kwh,
        **invoer,
    }
    tekst = json.dumps(regel, ensure_ascii=False)
    try:
        doel = pad()
        doel.parent.mkdir(parents=True, exist_ok=True)
        with doel.open("a", encoding="utf-8") as f:
            f.write(tekst + "\n")
    except OSError as fout:
        # Een logboek dat niet kan schrijven mag een voorspelling nooit doen falen.
        print(f"logboek: kon niet naar bestand schrijven ({fout})", flush=True)
    print("voorspelling", tekst, flush=True)
    return regel


def lees(bestand=None):
    """Het logboek als DataFrame. Een leeg of ontbrekend logboek geeft een lege tabel."""
    bestand = Path(bestand or pad())
    if not bestand.exists() or bestand.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_json(bestand, lines=True)
