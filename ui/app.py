"""Een klein scherm voor de energie-API, in zijn eigen container.

Deze app voorspelt zelf niets. Ze stuurt het uur dat je invult naar de API en toont het
antwoord. Waar de API staat, komt uit de omgevingsvariabele API_URL: in compose.yaml is dat
http://api:8000, de naam van de service. Niet localhost: dat is deze container zelf.
"""

import os
from datetime import date, datetime, time

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")

st.title("Elektriciteitsverbruik van een school")
st.caption(f"API: {API_URL}")

st.subheader("Gebouw en tijdstip")
kolom1, kolom2 = st.columns(2)
building_id = kolom1.number_input("Gebouw (building_id)", min_value=0, value=1)
site_id = kolom2.number_input("Site (site_id)", min_value=0, value=4)
dag = kolom1.date_input("Datum", value=date(2016, 12, 15))
uur = kolom2.slider("Uur", 0, 23, 14)
vakantie = st.checkbox("Schoolvakantie", value=False)
square_feet = st.number_input("Oppervlakte (square feet)", min_value=1.0, value=80000.0)

st.subheader("Weer")
temperatuur = st.number_input("Temperatuur (°C)", min_value=-60.0, max_value=60.0, value=3.5)

st.subheader("Recent verbruik (kWh per uur)")
kolom3, kolom4 = st.columns(2)
lag_24 = kolom3.number_input("Zelfde uur gisteren", min_value=0.0, value=410.0)
lag_168 = kolom4.number_input("Zelfde uur vorige week", min_value=0.0, value=402.0)

with st.expander("Meer gegevens (optioneel)"):
    dew = st.number_input("Dauwpunt (°C)", min_value=-60.0, max_value=60.0, value=1.0)
    wind = st.number_input("Wind (m/s)", min_value=0.0, value=4.2)
    wolken = st.number_input("Bewolking (0 tot 9)", min_value=0.0, max_value=9.0, value=4.0)
    neerslag = st.number_input("Neerslag laatste uur (mm)", min_value=0.0, value=0.0)
    bouwjaar = st.number_input("Bouwjaar", min_value=1800, max_value=2100, value=1990)
    verdiepingen = st.number_input("Verdiepingen", min_value=0, max_value=200, value=3)
    lag_48 = st.number_input("Zelfde uur eergisteren (kWh)", min_value=0.0, value=395.0)
    rol_24 = st.number_input("Gemiddelde van de dag ervoor (kWh)", min_value=0.0, value=260.0)
    rol_168 = st.number_input("Gemiddelde van de week ervoor (kWh)", min_value=0.0, value=255.0)

if st.button("Voorspel"):
    verzoek = {
        "building_id": int(building_id),
        "site_id": int(site_id),
        "timestamp": datetime.combine(dag, time(hour=int(uur))).isoformat(),
        "is_vakantie": int(vakantie),
        "air_temperature": float(temperatuur),
        "dew_temperature": float(dew),
        "wind_speed": float(wind),
        "cloud_coverage": float(wolken),
        "precip_depth_1_hr": float(neerslag),
        "square_feet": float(square_feet),
        "year_built": float(bouwjaar),
        "floor_count": float(verdiepingen),
        "lag_24": float(lag_24),
        "lag_48": float(lag_48),
        "lag_168": float(lag_168),
        "rol_24": float(rol_24),
        "rol_168": float(rol_168),
    }
    try:
        antwoord = httpx.post(f"{API_URL}/predict", json=verzoek, timeout=30)
    except httpx.HTTPError as fout:
        st.error(f"De API antwoordt niet: {fout}")
    else:
        if antwoord.status_code == 200:
            uit = antwoord.json()
            st.metric(
                f"Voorspeld verbruik (kwantiel {uit['kwantiel']:.2f})",
                f"{uit['voorspelling_kwh']:,.0f} kWh",
            )
            st.caption(f"Modelversie: {uit['modelversie']}")
        elif antwoord.status_code == 422:
            st.error("De API weigert deze invoer:")
            for d in antwoord.json()["details"]:
                st.write(f"- **{d['veld']}**: {d['melding']}")
        else:
            st.error(f"Onverwacht antwoord van de API: {antwoord.status_code}")
