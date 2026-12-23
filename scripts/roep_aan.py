"""Roep een endpoint aan, het jouwe of dat van je buur.

python scripts/roep_aan.py                                  # lokaal, http://127.0.0.1:8000
python scripts/roep_aan.py https://jouw-dienst.onrender.com # de dienst op Render

Pas scripts/voorbeeld_verzoek.json aan om een ander gebouw of uur te proberen.
"""

import json
import sys
import time
from pathlib import Path

import httpx

VERZOEK = Path(__file__).with_name("voorbeeld_verzoek.json")


def main(argv):
    basis = argv[0] if argv else "http://127.0.0.1:8000"
    klant = json.loads(VERZOEK.read_text(encoding="utf-8"))

    antwoord = httpx.post(f"{basis}/predict", json=klant, timeout=30)
    print(antwoord.status_code, antwoord.reason_phrase)
    print(antwoord.json())
    if antwoord.status_code != 200:
        return

    with httpx.Client(base_url=basis, timeout=30) as client:
        start = time.perf_counter()
        for _ in range(100):
            client.post("/predict", json=klant)
        per_stuk = (time.perf_counter() - start) / 100
    print(f"100 verzoeken, gemiddeld {per_stuk * 1000:.1f} ms per verzoek")


if __name__ == "__main__":
    main(sys.argv[1:])
