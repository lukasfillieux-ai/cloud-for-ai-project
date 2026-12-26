"""Is de input van vandaag nog dezelfde als die waarop het model getraind werd?

python -m src.drift                      # het hele logboek tegen de trainingsdata
python -m src.drift --laatste 200        # enkel de laatste 200 verzoeken

Per feature één getal: de populatiestabiliteitsindex (PSI). Vuistregel uit de kredietsector,
waar PSI vandaan komt:

    < 0.10     niets aan de hand
    0.10-0.25  kijk ernaar
    > 0.25     de verdeling is verschoven, het model ziet iets wat het niet kent

Geeft exit code 1 als één feature boven de drempel uit `configs/default.yaml` gaat. Zo kan
een planner of pipeline erop reageren, net als op een falende test.

De referentie is de trainingsperiode (alles voor `split.testvanaf`), want dat is wat het model
gezien heeft. Het logboek heeft alleen de velden van het verzoek, dus de kalenderfeatures
worden uit het tijdstip afgeleid, op dezelfde manier als bij het trainen.
"""

import sys

import numpy as np
import pandas as pd

from src import logboek
from src.config import laad_config
from src.data import laad_data, laad_vakanties
from src.features import bouw_featuretabel, numerieke_features, tijd_features
from src.train import splits

# Een lege klasse geeft log(0). Een heel klein aandeel in de plaats, zoals elke implementatie doet.
EPS = 1e-4
# Een getal met zo weinig verschillende waarden (weekdag, is_vakantie) is eigenlijk een categorie.
MAX_CATEGORIEEN = 10


def psi(referentie, huidig):
    """PSI tussen twee verdelingen die al in dezelfde klassen zijn ingedeeld.

    `referentie` en `huidig` zijn aandelen per klasse: ze tellen elk op tot 1.

        PSI = som over de klassen van (huidig - referentie) * ln(huidig / referentie)
    """
    r = np.clip(referentie, EPS, None)
    h = np.clip(huidig, EPS, None)
    return float(np.sum((h - r) * np.log(h / r)))


def aandelen(referentie, huidig, n_klassen=10):
    """Deel beide reeksen in dezelfde klassen in en geef de aandelen per klasse.

    Getallen: tien klassen op de kwantielen van de referentie, zodat elke klasse daar ongeveer
    even vol zit. Wat buiten het bereik van de referentie valt, komt in de buitenste klasse.
    Categorieën (tekst, of een getal met weinig waarden): één klasse per waarde, ook voor
    waarden die de referentie nooit zag.
    """
    referentie, huidig = referentie.dropna(), huidig.dropna()
    numeriek = pd.api.types.is_numeric_dtype(referentie)
    if numeriek and referentie.nunique() > MAX_CATEGORIEEN:
        grenzen = np.unique(np.quantile(referentie, np.linspace(0, 1, n_klassen + 1)))
        grenzen[0], grenzen[-1] = -np.inf, np.inf
        r = pd.cut(referentie, grenzen).value_counts(normalize=True, sort=False)
        h = pd.cut(huidig, grenzen).value_counts(normalize=True, sort=False)
        return r.to_numpy(), h.to_numpy()
    waarden = sorted(set(referentie) | set(huidig))
    r = referentie.value_counts(normalize=True).reindex(waarden, fill_value=0)
    h = huidig.value_counts(normalize=True).reindex(waarden, fill_value=0)
    return r.to_numpy(), h.to_numpy()


def drift_features(cfg, huidig):
    """De features die we kunnen vergelijken: wat in het model zit én in het logboek staat."""
    categorisch = cfg["features"]["categorisch"]
    return [f for f in categorisch + numerieke_features(cfg) if f in huidig.columns]


def identifier_features(cfg, referentie):
    """Categorische features met zoveel waarden dat PSI er niets zinnigs over zegt (building_id).

    Met k klassen en n verzoeken is de ruis van PSI grofweg (k - 1) / n. Bij 115 gebouwen en 300
    verzoeken is dat 0,38, ruim boven de drempel zonder dat er iets veranderd is. Voor zo'n
    feature meten we iets anders: komt er een waarde binnen die het model nooit zag?
    """
    return [
        f
        for f in cfg["features"]["categorisch"]
        if f in referentie.columns and referentie[f].nunique() > MAX_CATEGORIEEN
    ]


def als_tekst(reeks):
    """Dezelfde waarde moet hetzelfde heten, ook als het ene dtype object is en het andere int."""
    try:
        return pd.to_numeric(reeks).astype("int64").astype(str)
    except (ValueError, TypeError):
        return reeks.astype(str)


def onbekende_aandelen(referentie, huidig, features):
    """Per feature het aandeel verzoeken met een waarde die in de trainingsdata niet voorkwam."""
    uitkomst = {}
    for f in features:
        bekend = set(als_tekst(referentie[f].dropna()))
        uitkomst[f] = float((~als_tekst(huidig[f].dropna()).isin(bekend)).mean())
    return pd.Series(uitkomst, name="onbekend").sort_values(ascending=False)


def bereid_logboek_voor(log):
    """Het logboek heeft een tijdstip als tekst. Haal er de tijdfeatures uit."""
    log = log.copy()
    log["timestamp"] = logboek.naar_tijdstip(log["timestamp"])
    return tijd_features(log)


def rapport(referentie, huidig, features):
    """De PSI per feature, de grootste bovenaan."""
    waarden = {}
    for f in features:
        if referentie[f].notna().any() and huidig[f].notna().any():
            waarden[f] = psi(*aandelen(referentie[f], huidig[f]))
    return pd.Series(waarden, name="psi").sort_values(ascending=False)


def instellingen(cfg):
    m = cfg.get("monitoring", {})
    return (
        m.get("drempel_psi", 0.25),
        m.get("kijk_psi", 0.10),
        m.get("minimum_verzoeken", 100),
        m.get("max_onbekend", 0.05),
    )


def main(argv):
    cfg = laad_config()
    drempel, kijk, minimum, max_onbekend = instellingen(cfg)

    huidig = logboek.lees()
    if "--laatste" in argv:
        huidig = huidig.tail(int(argv[argv.index("--laatste") + 1]))
    if len(huidig) < minimum:
        print(
            f"Pas {len(huidig)} verzoeken in het logboek. Te weinig om iets te zeggen ({minimum})."
        )
        return 0

    features = bouw_featuretabel(laad_data(cfg), cfg, laad_vakanties(cfg))
    referentie, _ = splits(features, cfg)
    huidig = bereid_logboek_voor(huidig)

    identifiers = identifier_features(cfg, referentie)
    vergelijkbaar = drift_features(cfg, huidig)
    uitslag = rapport(referentie, huidig, [f for f in vergelijkbaar if f not in identifiers])
    onbekend = onbekende_aandelen(referentie, huidig, [f for f in identifiers if f in huidig])

    print(f"{len(huidig)} verzoeken tegen {len(referentie)} trainingsrijen\n")
    for feature, waarde in uitslag.items():
        teken = "ALARM" if waarde > drempel else ("kijk" if waarde > kijk else "ok")
        print(f"  {feature:<26} {waarde:6.3f}   {teken}")
    if not onbekend.empty:
        print(f"\nWaarden die het model nooit zag (alarm boven {max_onbekend:.0%}):")
        for feature, aandeel in onbekend.items():
            teken = "ALARM" if aandeel > max_onbekend else "ok"
            print(f"  {feature:<26} {aandeel:6.1%}   {teken}")

    te_hoog = list(uitslag[uitslag > drempel].index)
    te_veel_onbekend = list(onbekend[onbekend > max_onbekend].index)
    if not te_hoog and not te_veel_onbekend:
        print(f"\nGeen drift boven {drempel}.")
        return 0
    if te_hoog:
        print(f"\nDRIFT: {', '.join(te_hoog)} boven {drempel}.")
    if te_veel_onbekend:
        print(f"\nONBEKEND: nieuwe waarden in {', '.join(te_veel_onbekend)}.")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
