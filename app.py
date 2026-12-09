from datetime import datetime
import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Weather Forecast", layout="centered")


@st.cache_resource
def load_models(path: str = "kakra_model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


try:
    bundle = load_models()
except FileNotFoundError:
    st.error("kakra_model.pkl not found in the current directory.")
    st.stop()

city = bundle.get("city", "Local")
rain_model = bundle["rain_model"]
temp_model = bundle["temp_model"]
hum_model = bundle["hum_model"]
rain_features = bundle["rain_features"]

st.title(f"Weather Forecast — {city}")

col1, col2 = st.columns(2)

with col1:
    current_temp = st.number_input("Current Temperature (°C)", value=24.0, step=0.5)
    humidity = st.number_input("Current Humidity (%)", min_value=0.0, max_value=100.0, value=65.0, step=1.0)
    pressure = st.number_input("Surface Pressure (hPa)", min_value=850.0, max_value=1100.0, value=1013.0, step=0.5)
    current_hour = st.number_input("Current Hour (0–23)", min_value=0, max_value=23, value=datetime.now().hour, step=1)

with col2:
    temp_max = st.number_input("Daily Max Temperature (°C)", value=28.5, step=0.5)
    temp_min = st.number_input("Daily Min Temperature (°C)", value=18.0, step=0.5)
    precipitation = st.number_input("Precipitation (mm)", min_value=0.0, value=0.0, step=0.5)
    wind_speed = st.number_input("Max Wind Speed (km/h)", min_value=0.0, value=12.0, step=0.5)

if st.button("Predict", type="primary"):
    today_df = pd.DataFrame([{
        "temperature_2m_max": temp_max,
        "temperature_2m_min": temp_min,
        "precipitation_sum": precipitation,
        "wind_speed_10m_max": wind_speed,
        "relative_humidity_2m": humidity,
        "surface_pressure": pressure,
    }])[rain_features]

    will_rain = rain_model.predict(today_df)[0]
    rain_prob = rain_model.predict_proba(today_df)[0][1] * 100

    temp_step = current_temp
    hum_step = humidity
    rows = []

    for step in range(1, 6):
        next_hour = (int(current_hour) + step) % 24
        temp_step = float(temp_model.predict(pd.DataFrame([{"temperature_2m": temp_step, "hour": next_hour}]))[0])
        hum_step = float(hum_model.predict(pd.DataFrame([{"relative_humidity_2m": hum_step, "hour": next_hour}]))[0])
        rows.append({
            "Hour": f"{next_hour:02d}:00",
            "Temperature (°C)": round(temp_step, 1),
            "Humidity (%)": round(hum_step, 1),
        })

    forecast_df = pd.DataFrame(rows)

    st.divider()

    m1, m2 = st.columns(2)
    m1.metric("Rain Tomorrow", "Yes" if will_rain == 1 else "No")
    m2.metric("Rain Probability", f"{rain_prob:.0f}%")

    st.subheader("Next 5 Hours")
    st.dataframe(forecast_df, hide_index=True, use_container_width=True)

    c1, c2 = st.columns(2)
    c1.line_chart(forecast_df.set_index("Hour")["Temperature (°C)"])
    c2.line_chart(forecast_df.set_index("Hour")["Humidity (%)"])