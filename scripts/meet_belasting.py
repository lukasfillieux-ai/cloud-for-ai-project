"""Meet de latency en de doorvoer van een endpoint, met 1, 4 en 16 gelijktijdige clients.

python scripts/meet_belasting.py                                  # lokaal
python scripts/meet_belasting.py https://jouw-dienst.onrender.com # op Render

Elke client stuurt 100 verzoeken. Je ziet per niveau hoeveel verzoeken per seconde de dienst
aankan, en hoe de wachttijd groeit zodra ze moeten wachten op elkaar.
Let op: dit logt 700 voorspellingen. Verwijder logs/voorspellingen.jsonl daarna als je
het logboek schoon wil houden voor de driftmeting.
"""

import json
import sys
import threading
import time
from pathlib import Path

import httpx

VERZOEK = Path(__file__).with_name("voorbeeld_verzoek.json")
PER_CLIENT = 100


def percentiel(waarden, p):
    waarden = sorted(waarden)
    return waarden[min(len(waarden) - 1, int(len(waarden) * p))]


def werk(basis, klant, uitslag):
    with httpx.Client(base_url=basis, timeout=60) as client:
        for _ in range(PER_CLIENT):
            start = time.perf_counter()
            client.post("/predict", json=klant)
            uitslag.append((time.perf_counter() - start) * 1000)


def main(argv):
    basis = argv[0] if argv else "http://127.0.0.1:8000"
    klant = json.loads(VERZOEK.read_text(encoding="utf-8"))
    httpx.post(f"{basis}/predict", json=klant, timeout=60)  # warm op: het eerste verzoek is koud

    print(f"{'clients':>8} {'per seconde':>12} {'mediaan ms':>11} {'traagste 5% ms':>15}")
    for clients in (1, 4, 16):
        uitslag = []
        draden = [
            threading.Thread(target=werk, args=(basis, klant, uitslag)) for _ in range(clients)
        ]
        start = time.perf_counter()
        for d in draden:
            d.start()
        for d in draden:
            d.join()
        duur = time.perf_counter() - start
        print(
            f"{clients:>8} {len(uitslag) / duur:>12.1f} {percentiel(uitslag, 0.5):>11.1f} "
            f"{percentiel(uitslag, 0.95):>15.1f}"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
