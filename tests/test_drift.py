"""De driftdetector: PSI op getallen die je met de hand narekent, en op de echte features."""

import numpy as np
import pandas as pd
import pytest

from src.api import Uurverzoek
from src.drift import (
    aandelen,
    bereid_logboek_voor,
    drift_features,
    identifier_features,
    instellingen,
    onbekende_aandelen,
    psi,
    rapport,
)


def test_psi_van_identieke_verdelingen_is_nul():
    r = np.array([0.25, 0.25, 0.25, 0.25])
    assert psi(r, r) == pytest.approx(0)


def test_psi_klopt_met_de_formule_op_een_rekenvoorbeeld():
    r, h = np.array([0.5, 0.5]), np.array([0.8, 0.2])
    verwacht = (0.8 - 0.5) * np.log(0.8 / 0.5) + (0.2 - 0.5) * np.log(0.2 / 0.5)
    assert psi(r, h) == pytest.approx(verwacht)


def test_psi_is_groot_bij_een_verschoven_verdeling():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 5000))
    assert psi(*aandelen(ref, pd.Series(rng.normal(0, 1, 500)))) < 0.10
    assert psi(*aandelen(ref, pd.Series(rng.normal(3, 1, 500)))) > 0.25


def test_een_nooit_geziene_categorie_telt_mee():
    ref = pd.Series([0, 1] * 500)  # twee waarden: een categorie, geen getal
    nieuw = pd.Series([0, 1, 2] * 100)  # waarde 2 zag het model nooit
    assert psi(*aandelen(ref, nieuw)) > 0.25


def logboekachtig(train, aantal=300):
    """Een steekproef uit de trainingsrijen, in de vorm van het logboek: tijdstip als tekst."""
    velden = list(Uurverzoek.model_fields)
    log = train.sample(aantal, random_state=1)[velden].copy()
    log["timestamp"] = log["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    return log


def test_normaal_verkeer_geeft_geen_alarm(train_test, cfg):
    train, _ = train_test
    huidig = bereid_logboek_voor(logboekachtig(train))
    uitslag = rapport(train, huidig, drift_features(cfg, huidig))
    assert uitslag.max() < 0.25


def test_verschoven_temperatuur_geeft_alarm_op_precies_die_feature(train_test, cfg):
    train, _ = train_test
    log = logboekachtig(train)
    log["air_temperature"] += 15  # een weerfeed die structureel veel te warm meldt
    huidig = bereid_logboek_voor(log)
    uitslag = rapport(train, huidig, drift_features(cfg, huidig))
    assert uitslag["air_temperature"] > 0.25
    assert uitslag["lag_24"] < 0.25  # wat niet verschoof, blijft rustig


def test_verschoven_verbruik_geeft_alarm_op_de_lags(train_test, cfg):
    train, _ = train_test
    log = logboekachtig(train)
    log[["lag_24", "lag_48", "lag_168", "rol_24", "rol_168"]] *= 0.3
    huidig = bereid_logboek_voor(log)
    uitslag = rapport(train, huidig, drift_features(cfg, huidig))
    assert uitslag["lag_24"] > 0.25
    assert uitslag["air_temperature"] < 0.25


def test_instellingen_hebben_standaardwaarden_zonder_config_blok(cfg):
    zonder = {k: v for k, v in cfg.items() if k != "monitoring"}
    assert instellingen(zonder) == (0.25, 0.10, 100, 0.05)


def gebouwen(ids):
    """Een tabel met enkel building_id, als object zoals in de echte featuretabel."""
    return pd.DataFrame({"building_id": pd.Series(ids, dtype=object)})


def test_veel_gebouwen_geven_met_psi_een_vals_alarm_en_worden_daarom_apart_gemeten(cfg):
    """115 gebouwen en 300 verzoeken: PSI geeft ruis van (115 - 1) / 300 = 0,38, zonder drift."""
    rng = np.random.default_rng(0)
    referentie = gebouwen(np.repeat(np.arange(115), 100))
    huidig = gebouwen(rng.integers(0, 115, 300))

    ruw = psi(*aandelen(referentie["building_id"], huidig["building_id"]))
    assert ruw > 0.25  # dit is het vals alarm dat we vermijden

    assert identifier_features(cfg, referentie) == ["building_id"]
    assert onbekende_aandelen(referentie, huidig, ["building_id"])["building_id"] == 0


def test_een_nieuw_gebouw_wordt_gemeld(cfg):
    referentie = gebouwen(np.repeat(np.arange(115), 10))
    huidig = pd.DataFrame({"building_id": [1, 2, 3, 500, 501]})  # int, zoals in het logboek
    aandeel = onbekende_aandelen(referentie, huidig, ["building_id"])["building_id"]
    assert aandeel == pytest.approx(0.4)


def test_weinig_gebouwen_blijven_gewoon_met_psi_gemeten(cfg, train_test):
    train, _ = train_test
    assert identifier_features(cfg, train) == []
