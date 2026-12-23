"""Het energiemodel achter een endpoint.

uvicorn src.api:app --reload

Open daarna http://127.0.0.1:8000/docs

De client stuurt één uur op: het gebouw, het weer en het recente verbruik (de lags). De API
berekent de kalenderfeatures zelf uit het tijdstip en geeft het 75e percentiel terug.
Deze module importeert bewust niets uit src.data of src.train, zodat het image klein blijft.
"""

import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src import logboek
from src.config import MODEL_PAD, laad_config
from src.features import alle_features
from src.metrics import optimaal_kwantiel

cfg = laad_config()
toestand = {}


def versie():
    """Komt uit de omgeving, niet uit de code. In CI is het de commit waaruit het image komt."""
    return os.environ.get("APP_VERSIE", "onbekend")


@asynccontextmanager
async def levensduur(app):
    """Laad het model één keer, bij het opstarten. Niet bij elk verzoek."""
    model = joblib.load(os.environ.get("MODEL_PAD", MODEL_PAD))
    toestand["model"] = model
    toestand["categorie_dtypes"] = categorie_dtypes(model)
    yield
    toestand.clear()


def categorie_dtypes(model):
    """Welk dtype de categorische kolommen hadden bij het trainen (object of int64).

    Een OrdinalEncoder weigert een kolom met een ander dtype dan waarop hij leerde. Dat dtype
    hangt af van hoe de featuretabel gebouwd werd, dus lezen we het uit het model zelf.
    """
    encoder = model.regressor_.named_steps["voor"].named_transformers_["cat"]
    return {k: c.dtype for k, c in zip(encoder.feature_names_in_, encoder.categories_, strict=True)}


app = FastAPI(title="Energievoorspelling voor scholen", lifespan=levensduur)


class Uurverzoek(BaseModel):
    """Het contract: wat een client moet opsturen. Eén gebouw, één uur.

    Wat hier niet door komt, krijgt een 422 en bereikt het model nooit. Verbruik is in kWh per
    uur, temperaturen in graden Celsius, het tijdstip in lokale tijd (zoals in de ASHRAE-data).
    """

    model_config = ConfigDict(extra="forbid")  # een tikfout in een veldnaam is een fout

    building_id: int = Field(ge=0)
    site_id: int = Field(ge=0)
    timestamp: datetime
    is_vakantie: Literal[0, 1] = 0

    air_temperature: float = Field(ge=-60, le=60)
    dew_temperature: float | None = Field(default=None, ge=-60, le=60)
    wind_speed: float | None = Field(default=None, ge=0, le=120)
    cloud_coverage: float | None = Field(default=None, ge=0, le=9)
    precip_depth_1_hr: float | None = Field(default=None, ge=-1, le=500)

    square_feet: float = Field(gt=0, le=10_000_000)
    year_built: float | None = Field(default=None, ge=1800, le=2100)
    floor_count: float | None = Field(default=None, ge=0, le=200)

    # Een bedrag in Wh in plaats van kWh valt hier meteen buiten.
    lag_24: float = Field(ge=0, le=100_000)
    lag_48: float | None = Field(default=None, ge=0, le=100_000)
    lag_168: float = Field(ge=0, le=100_000)
    rol_24: float | None = Field(default=None, ge=0, le=100_000)
    rol_168: float | None = Field(default=None, ge=0, le=100_000)


class Voorspelling(BaseModel):
    """Wat de client terugkrijgt."""

    voorspelling_kwh: float
    kwantiel: float
    modelversie: str


@app.exception_handler(RequestValidationError)
async def ongeldige_invoer(request, fout):
    """Een nette fout in plaats van een stacktrace: welk veld, en wat er mis is."""
    details = [
        {"veld": ".".join(str(d) for d in e["loc"][1:]) or "body", "melding": e["msg"]}
        for e in fout.errors()
    ]
    return JSONResponse(status_code=422, content={"fout": "Ongeldige invoer", "details": details})


def bouw_rij(verzoek, dtypes=None):
    """Eén verzoek wordt één rij met precies de features van het model, in dezelfde volgorde."""
    d = verzoek.model_dump()
    ts = pd.Timestamp(d.pop("timestamp"))
    d.update(uur=ts.hour, weekdag=ts.dayofweek, maand=ts.month, is_weekend=int(ts.dayofweek >= 5))
    kolommen = alle_features(cfg)
    rij = {k: (np.nan if d.get(k) is None else d[k]) for k in kolommen}
    return pd.DataFrame([rij], columns=kolommen).astype(dtypes or {})


@app.get("/health")
def health():
    """Leeft de service, is het model geladen, en welke versie draait er?"""
    return {"status": "ok", "model_geladen": "model" in toestand, "versie": versie()}


@app.post("/predict")
def predict(verzoek: Uurverzoek) -> Voorspelling:
    start = time.perf_counter()
    rij = bouw_rij(verzoek, toestand["categorie_dtypes"])
    kwh = round(float(toestand["model"].predict(rij)[0]), 2)

    logboek.schrijf(
        invoer=verzoek.model_dump(mode="json"),
        voorspelling_kwh=kwh,
        latency_ms=(time.perf_counter() - start) * 1000,
        versie=versie(),
    )
    k = cfg["kosten"]
    return Voorspelling(
        voorspelling_kwh=kwh,
        kwantiel=optimaal_kwantiel(k["fp_per_kwh"], k["fn_per_kwh"]),
        modelversie=versie(),
    )
