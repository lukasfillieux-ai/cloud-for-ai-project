# Dagvoorspelling elektriciteitsverbruik voor scholen (ASHRAE GEP III)

Per school het uurverbruik (kWh) voorspellen voor de komende 24 uur, op basis van weer, kalender
en recent verbruik. We voorspellen het **75e percentiel** in plaats van het gemiddelde, want een
tekort (€0,06/kWh) is drie keer duurder dan een overschot (€0,02/kWh).
Zie het scopingdocument voor de uitleg.

## Data klaarzetten

De data is te groot voor GitHub. Download van de Kaggle-competitie *ASHRAE – Great Energy
Predictor III* deze drie bestanden en zet ze in `data/`:

- `train.csv`
- `building_metadata.csv`
- `weather_train.csv`

Staan ze elders, pas dan de paden aan in `configs/default.yaml`. De bestanden in `data/` worden
niet gecommit (zie `.gitignore`).

## Draaien

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

pytest                          # draait op nagemaakte data, de echte bestanden zijn niet nodig
ruff check . ; ruff format --check .
python -m src.train             # traint 2 modellen, vergelijkt met de baseline, schrijft models/model.joblib
python -m src.predict 2016-12-15   # voorspelt die dag, schrijft outputs/voorspelling_2016-12-15.csv
```

Daarna kan je het model als dienst draaien, zie [Als dienst](#als-dienst-api-scherm-docker-render).

Draai alles **vanuit deze map**, niet vanuit `src/`.

## Wat waar staat

```
configs/default.yaml   paden, sites, features, kosten, de splitdatum. Geen code
ruff.toml              regels voor opmaak en stijl
src/
  config.py            leest de config, controleert dat geen lag korter is dan de horizon
  schema.py            hoe de data eruit hoort te zien (Pandera): gebouwen, verbruik, weer en de modeltabel
  data.py              inlezen, valideren, defecte meters (lange nulreeksen) verwijderen
  features.py          kalender, lags en voortschrijdende gemiddelden, zonder lekken
  doel.py              log1p-omrekening van het doel
  metrics.py           RMSLE, CV(RMSE), NMBE, pinball, kost van onevenwicht
  train.py             pijplijn bouwen, 2 modellen trainen, vergelijken met de baseline, wegschrijven
  predict.py           model laden, een dag voorspellen
  api.py               het model achter een endpoint (FastAPI), met inputvalidatie (Pydantic)
  logboek.py           elke voorspelling bijhouden: input, voorspelling, latency, versie
  monitoring.py        het logboek samenvatten: aantal, latency, verdeling, en achteraf de fout
  drift.py             is de input verschoven t.o.v. de trainingsdata? (PSI per feature)
scripts/
  roep_aan.py          roept een endpoint aan, lokaal of op Render
  simuleer_verkeer.py  vult het logboek met normaal of bewust verschoven verkeer
  voorbeeld_verzoek.json
ui/                    het scherm (Streamlit), met een eigen Dockerfile
Dockerfile             het image van de API
compose.yaml           API en scherm samen: docker compose up --build
tests/
  conftest.py          nagemaakte ASHRAE-data
  test_data.py         klopt de data? breekt het schema op kapotte data?
  test_features.py     ziet het model de toekomst niet?
  test_metrics.py      de metrieken op getallen die je met de hand narekent
  test_model.py        vorm, seed, dekking, richting, baseline, opslaan, een dag voorspellen
  test_api.py          geldig verzoek, nette fouten, logboek, versie
  test_drift.py        PSI op rekenvoorbeelden en op verschoven features
  test_monitoring.py   latency-percentielen, verdeling, de fout achteraf
.github/workflows/    testen, images bouwen, uitrollen (ci.yml)
data/                  hier komen de Kaggle-bestanden (niet committen)
notebooks/             verkenning
models/                model.joblib en versies.txt gaan mee in git, de rest niet
outputs/               wordt aangemaakt door src.predict (niet committen)
```

## Belangrijke keuzes

- **Kwantielregressie.** Het kwantiel volgt uit de kosten: `q = kost_fn / (kost_fn + kost_fp)`.
  Wijzig je de kosten in de config, dan verandert het kwantiel mee.
- **Geen toekomst.** Elke lag is minstens 24 uur oud. Een voorspelling voor de komende 24 uur
  gebruikt dus enkel verbruik dat op dat moment al gemeten was.
- **Tijdsgebonden split.** Alles voor `split.testvanaf` is train, alles erna is test. Nooit
  willekeurig splitsen bij een tijdreeks.
- **Twee modellen plus een baseline.** Het gekozen model voorspelt q = 0,75. Het vergelijkingsmodel
  is dezelfde boosting op q = 0,5 (`vergelijking.kwantiel` in de config). Zo zie je wat de
  kostengedreven drempel oplevert: q = 0,5 scoort mogelijk beter op RMSLE, maar kost meer.
- **Schema's.** Pandera controleert de ruwe bestanden en de tabel waarmee het model traint. Een
  negatief verbruik, een onmogelijke temperatuur of een uur van 25 laat het programma stoppen.
- **Baseline.** Het model moet goedkoper zijn dan "zelfde uur vorige week" (`kostratio ≤ 1`),
  anders schrijft `src.train` het model niet weg.
- **Weer.** De dataset bevat gemeten weer. In productie heb je een voorspelling, dus de
  testscores zijn te optimistisch.
- **Schoolvakanties.** Zet optioneel een csv met kolommen `site_id,datum` in `data/` en vul
  `vakantie_pad` in de config in. Zonder bestand staat `is_vakantie` overal op 0.
- **NMBE.** Positief betekent dat het model gemiddeld te hoog voorspelt. Bij q = 0,75 hoort die
  licht positief te zijn.


## Als dienst: API, scherm, Docker, Render

### Lokaal, zonder Docker

```bash
python -m src.train                      # maakt models/model.joblib en models/versies.txt
uvicorn src.api:app --reload             # http://127.0.0.1:8000/docs
python scripts/roep_aan.py               # roept de API aan
```

### Lokaal, met Docker

```bash
docker compose up --build                # scherm: http://127.0.0.1:8501, API: http://127.0.0.1:8000/docs
docker compose down
```

### Het endpoint

`POST /predict` krijgt één gebouw en één uur: het weer en het recente verbruik (lags). De API
rekent de kalenderfeatures zelf uit het tijdstip en geeft het 75e percentiel terug.
`GET /health` meldt of het model geladen is en welke versie draait.

Een ongeldig verzoek (een temperatuur van 500 graden, een negatief verbruik, een tikfout in een
veldnaam, kapotte JSON) krijgt status 422 met per veld wat er mis is. Het bereikt het model nooit
en er komt geen stacktrace terug.

### Logboek

Elke voorspelling komt als één JSON-regel in `logs/voorspellingen.jsonl` én in de standaarduitvoer:
de input, de voorspelling, de latency in ms en de modelversie. Op Render is de standaarduitvoer
(tabblad Logs) de enige plek waar het overleeft.

### Geen secrets

De code en de images bevatten geen enkel geheim. De API heeft er geen nodig. Wat de workflow nodig
heeft, staat in GitHub onder *Settings > Secrets and variables > Actions*:

| secret | waarvoor |
|---|---|
| `DOCKERHUB_USERNAME` | je Docker Hub-gebruikersnaam |
| `DOCKERHUB_TOKEN` | een access token van Docker Hub (geen wachtwoord) |
| `RENDER_DEPLOY_HOOK_API` | de deploy hook-URL van je API-service op Render |
| `RENDER_DEPLOY_HOOK_UI` | idem voor het scherm, optioneel |

`.env` staat in `.gitignore` en `.dockerignore`.

### De workflow (`.github/workflows/ci.yml`)

1. **test**: `ruff` en `pytest`. Draait bij elke push en pull request.
2. **images**: enkel op `main`, en enkel als test groen was. Bouwt het image, start het en doet een
   rooktest (model geladen, een voorspelling, een ongeldig verzoek geeft 422), en pusht dan pas naar
   Docker Hub met de commit als tag.
3. **deploy**: enkel als images groen was. Roept de deploy hook van Render aan met dat nieuwe image.

Zet op Render *Auto-Deploy* uit voor de image-service: dan kan enkel de workflow uitrollen.

### Het model en de versies

De trainingsdata (650 MB) staat niet in git, dus de build kan het model niet zelf trainen. Daarom
gaan `models/model.joblib` en `models/versies.txt` mee in git. `versies.txt` bevat de exacte versies
van scikit-learn, pandas, numpy en joblib waarmee je trainde. De Dockerfile installeert dezelfde
versies, anders kan het model in de container niet laden. Train je opnieuw, commit dan beide bestanden.


### Monitoring en drift

```bash
uvicorn src.api:app                                           # terminal 1
python scripts/simuleer_verkeer.py --verschuiving geen        # terminal 2: normaal verkeer (de controle)
python -m src.drift --laatste 300                             # PSI per feature, exit code 1 bij drift
python scripts/simuleer_verkeer.py --verschuiving sensor      # temperatuursensor wijkt 6 graden af
python -m src.drift --laatste 300                             # nu moeten temperatuur en dauwpunt alarm geven
python -m src.monitoring                                      # aantal, latency (p50, p95), verdeling
python -m src.monitoring --werkelijk                          # ook: de fout achteraf, tegen het echte verbruik
```

Verschuivingen: `sensor` (weerfeed +6 graden), `sluiting` (verbruik x0,4, de school is half leeg) en
`koudegolf` (8 graden kouder, verbruik x1,25). De drempels staan in `configs/default.yaml` onder
`monitoring`. PSI onder 0,10 is rust, tot 0,25 kijken, erboven alarm.

`building_id` krijgt geen PSI: bij 115 gebouwen en 300 verzoeken is de ruis alleen al (115 - 1) / 300 = 0,38.
In plaats daarvan meet de detector het aandeel verzoeken met een gebouw dat het model nooit zag.

`python scripts/meet_belasting.py [url]` meet latency en doorvoer met 1, 4 en 16 gelijktijdige clients.
