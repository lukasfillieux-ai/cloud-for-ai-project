"""Stuur verkeer naar de API, met of zonder verschuiving, zodat het logboek zich vult.

python scripts/simuleer_verkeer.py                          # normaal verkeer, 300 verzoeken
python scripts/simuleer_verkeer.py --verschuiving sensor    # de temperatuursensor wijkt af
python scripts/simuleer_verkeer.py --verschuiving sluiting  # de school is half leeg
python scripts/simuleer_verkeer.py --verschuiving koudegolf # kouder dan het model ooit zag
python scripts/simuleer_verkeer.py --url https://jouw-dienst.onrender.com

De verzoeken komen uit de trainingsperiode, zodat "geen" de controle is: dezelfde verdeling
als de referentie. Elke verschuiving verandert daarna precies één ding.
Start eerst de API (uvicorn src.api:app) en draai dit in een tweede terminal.
"""

import argparse
import sys
from pathlib import Path

import httpx
import pandas as pd

TEMPERATUUR = ["air_temperature", "dew_temperature"]
VERSCHUIVINGEN = ["geen", "sensor", "sluiting", "koudegolf"]
VERBRUIK = ["lag_24", "lag_48", "lag_168", "rol_24", "rol_168"]


def verschuif(rij, soort):
    """Pas één realistische verschuiving toe op een verzoek (een dict)."""
    if soort == "sensor":  # de weerfeed meldt structureel 6 graden te warm
        for k in TEMPERATUUR:
            rij[k] = None if rij[k] is None else rij[k] + 6
    elif soort == "sluiting":  # de school is half leeg: renovatie, lockdown, een lang verlof
        for k in VERBRUIK:
            rij[k] = None if rij[k] is None else rij[k] * 0.4
    elif soort == "koudegolf":  # 8 graden kouder, en het verbruik stijgt 25% mee
        for k in TEMPERATUUR:
            rij[k] = None if rij[k] is None else rij[k] - 8
        for k in VERBRUIK:
            rij[k] = None if rij[k] is None else rij[k] * 1.25
    return rij


def maak_verzoek(rij, velden):
    """Eén rij uit de featuretabel wordt een verzoek zoals een client het zou sturen."""
    verzoek = {}
    for veld in velden:
        waarde = rij[veld]
        if veld == "timestamp":
            verzoek[veld] = waarde.isoformat()
        elif pd.isna(waarde):
            verzoek[veld] = None
        else:
            verzoek[veld] = waarde.item() if hasattr(waarde, "item") else waarde
    return verzoek


def main():
    # Draai je `python scripts/simuleer_verkeer.py`, dan zoekt Python enkel in scripts/.
    # Zo vindt het ook de map src, ongeacht waar je het commando start.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.api import Uurverzoek
    from src.config import laad_config
    from src.data import laad_data, laad_vakanties
    from src.features import bouw_featuretabel
    from src.train import splits

    ruzie = argparse.ArgumentParser()
    ruzie.add_argument("--verschuiving", default="geen", choices=VERSCHUIVINGEN)
    ruzie.add_argument("--aantal", type=int, default=300)
    ruzie.add_argument("--url", default="http://127.0.0.1:8000")
    ruzie.add_argument("--seed", type=int, default=7)
    args = ruzie.parse_args()

    cfg = laad_config()
    features = bouw_featuretabel(laad_data(cfg), cfg, laad_vakanties(cfg))
    train, _ = splits(features, cfg)
    # Een verzoek zonder temperatuur of verbruik van gisteren zou de API terecht weigeren.
    kandidaten = train.dropna(subset=["air_temperature", "square_feet", "lag_24", "lag_168"])
    steekproef = kandidaten.sample(args.aantal, random_state=args.seed)

    velden = list(Uurverzoek.model_fields)
    statussen = {}
    with httpx.Client(base_url=args.url, timeout=30) as client:
        for _, rij in steekproef.iterrows():
            verzoek = verschuif(maak_verzoek(rij, velden), args.verschuiving)
            antwoord = client.post("/predict", json=verzoek)
            statussen[antwoord.status_code] = statussen.get(antwoord.status_code, 0) + 1
            if antwoord.status_code != 200 and statussen[antwoord.status_code] == 1:
                print(f"Eerste weigering ({antwoord.status_code}): {antwoord.text[:300]}")
                print(f"  verzoek: gebouw {verzoek['building_id']}, {verzoek['timestamp']}")
    print(f"{args.aantal} verzoeken, verschuiving '{args.verschuiving}': {statussen}")


if __name__ == "__main__":
    main()
