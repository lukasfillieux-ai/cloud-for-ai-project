# De API in een container.
#
#   python -m src.train                  # eerst: maakt models/model.joblib en models/versies.txt
#   docker build -t energie-api:1.0 .
#   docker run --rm -p 8000:8000 energie-api:1.0
#
# Open daarna http://127.0.0.1:8000/docs
#
# Het model wordt NIET in de build getraind: de trainingsdata (650 MB) staat niet in git.
# Daarom zitten models/model.joblib en models/versies.txt wél in de repo (zie .gitignore).

FROM python:3.12-slim

WORKDIR /app

# De versie van deze build. In CI is dat de commit; lokaal blijft het "onbekend".
# Dit is geen geheim: het staat ook in /health.
ARG APP_VERSIE=onbekend
ENV APP_VERSIE=${APP_VERSIE} PYTHONUNBUFFERED=1

# 1. Eerst enkel de dependencies, zodat deze laag in de cache blijft zolang ze niet veranderen.
#    versies.txt zijn constraints: dezelfde scikit-learn en pandas als waarmee je trainde.
COPY requirements-api.txt models/versies.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt -c versies.txt

# 2. Dan de code, de configuratie en het model.
COPY src/ src/
COPY configs/ configs/
COPY models/model.joblib models/model.joblib

# 3. Niet als root draaien, en een map waar het logboek in mag schrijven.
RUN useradd --create-home app && mkdir logs && chown app logs
USER app

EXPOSE 8000

# Render zet de poort in $PORT. Lokaal bestaat die niet en wordt het 8000.
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
