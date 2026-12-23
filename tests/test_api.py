"""Het endpoint: geldige verzoeken, nette fouten, het logboek en de versie."""

import json

import joblib
import pytest
from fastapi.testclient import TestClient

from src.api import Uurverzoek, app, cfg
from src.features import KALENDER, alle_features
from src.train import bouw_pijplijn

GELDIG = {
    "building_id": 1,
    "site_id": 4,
    "timestamp": "2016-05-10T14:00:00",
    "air_temperature": 3.5,
    "square_feet": 80000,
    "lag_24": 410.0,
    "lag_168": 402.0,
}


@pytest.fixture
def logbestand(tmp_path, monkeypatch):
    pad = tmp_path / "voorspellingen.jsonl"
    monkeypatch.setenv("LOGBOEK", str(pad))
    return pad


@pytest.fixture(params=["object", "int64"])
def client(request, model, train_test, cfg, tmp_path, monkeypatch, logbestand):
    """De API moet werken met een model getraind op object- én op int64-categorieën."""
    if request.param == "int64":
        train, _ = train_test
        kolommen = alle_features(cfg)
        x = train[kolommen].astype({"site_id": "int64", "building_id": "int64"})
        model = bouw_pijplijn(cfg).fit(x, train[cfg["doel"]["kolom"]])
    joblib.dump(model, tmp_path / "model.joblib")
    monkeypatch.setenv("MODEL_PAD", str(tmp_path / "model.joblib"))
    monkeypatch.setenv("APP_VERSIE", "test-1")
    with TestClient(app) as c:  # het `with` start de levensduur: het model wordt geladen
        yield c


def test_health_meldt_model_en_versie(client):
    antwoord = client.get("/health").json()
    assert antwoord == {"status": "ok", "model_geladen": True, "versie": "test-1"}


def test_geldig_verzoek_geeft_een_voorspelling(client):
    antwoord = client.post("/predict", json=GELDIG)
    assert antwoord.status_code == 200
    uit = antwoord.json()
    assert uit["voorspelling_kwh"] >= 0
    assert uit["kwantiel"] == pytest.approx(0.75)
    assert uit["modelversie"] == "test-1"


@pytest.mark.parametrize(
    "wijziging",
    [
        {"air_temperature": 500},  # onmogelijke temperatuur
        {"lag_24": -5},  # een verbruik is nooit negatief
        {"lag_24": 5_000_000},  # Wh in plaats van kWh
        {"square_feet": 0},
        {"timestamp": "gisteren"},
        {"is_vakantie": 2},
        {"lag_168": None},  # verplicht veld ontbreekt
        {"air_temperatuur": 3.0},  # tikfout in een veldnaam
    ],
)
def test_ongeldig_verzoek_geeft_nette_fout_zonder_stacktrace(client, wijziging):
    verzoek = {**GELDIG, **wijziging}
    verzoek = {k: v for k, v in verzoek.items() if v is not None}
    antwoord = client.post("/predict", json=verzoek)

    assert antwoord.status_code == 422
    uit = antwoord.json()
    assert uit["fout"] == "Ongeldige invoer"
    assert uit["details"] and all({"veld", "melding"} <= d.keys() for d in uit["details"])
    assert "Traceback" not in antwoord.text


def test_kapotte_json_geeft_ook_een_nette_fout(client):
    antwoord = client.post(
        "/predict", content="{kapot", headers={"content-type": "application/json"}
    )
    assert antwoord.status_code == 422
    assert "Traceback" not in antwoord.text


def test_elke_voorspelling_komt_in_het_logboek(client, logbestand):
    client.post("/predict", json=GELDIG)
    client.post("/predict", json={**GELDIG, "lag_24": 300.0})

    regels = [json.loads(r) for r in logbestand.read_text(encoding="utf-8").splitlines()]
    assert len(regels) == 2
    eerste = regels[0]
    assert eerste["lag_24"] == 410.0 and eerste["building_id"] == 1  # de input
    assert eerste["voorspelling_kwh"] >= 0  # de voorspelling
    assert eerste["latency_ms"] >= 0  # de latency
    assert eerste["versie"] == "test-1"  # de modelversie


def test_een_ongeldig_verzoek_komt_niet_in_het_logboek(client, logbestand):
    client.post("/predict", json={**GELDIG, "air_temperature": 500})
    assert not logbestand.exists()


def test_api_kan_alle_features_van_het_model_aanleveren():
    """Verandert iemand de features in de config, dan valt dit op voor het in productie gaat."""
    velden = set(Uurverzoek.model_fields) - {"timestamp"}
    afgeleid = set(KALENDER) - {"is_vakantie"}
    ontbreekt = set(alle_features(cfg)) - velden - afgeleid
    assert not ontbreekt, f"De API kan deze features niet aanleveren: {ontbreekt}"
