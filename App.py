import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import date
from pathlib import Path

# -----------------------------------
# 1. Load saved model and artifacts
# -----------------------------------

BASE_DIR = Path(__file__).parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

model = joblib.load(ARTIFACT_DIR / "climate_model.joblib")
preprocessor = joblib.load(ARTIFACT_DIR / "preprocessor.joblib")
feature_columns = joblib.load(ARTIFACT_DIR / "feature_columns.joblib")
locations = joblib.load(ARTIFACT_DIR / "location_options.joblib")


# -----------------------------------
# 2. Page configuration
# -----------------------------------

st.set_page_config(
    page_title="Climate-Sensitive Mortality Predictor",
    page_icon="🌍",
    layout="centered"
)

st.title("🌍 Climate-Sensitive Mortality Predictor")

st.write(
    "This application uses a trained machine learning model "
    "to classify whether a recorded death may be climate-sensitive."
)

st.info(
    "This is an educational capstone prototype. Predictions are "
    "model estimates, not medical diagnoses or evidence of causation."
)


# -----------------------------------
# 3. Collect user inputs
# -----------------------------------

st.header("Enter Record Information")

with st.form("prediction_form"):

    st.subheader("Demographic Information")

    col1, col2 = st.columns(2)

    with col1:
        zone = st.selectbox(
            "Zone",
            ["Peri_urban", "Rural"]
        )

    with col2:
        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

    age = st.number_input(
        "Age",
        min_value=0.0,
        max_value=110.0,
        value=25.0,
        step=1.0
    )

    st.subheader("Geographic Information")

    location = st.selectbox(
        "Location",
        locations
    )

    col3, col4 = st.columns(2)

    with col3:
        latitude = st.number_input(
            "Latitude",
            value=0.55,
            format="%.6f"
        )

    with col4:
        longitude = st.number_input(
            "Longitude",
            value=33.50,
            format="%.6f"
        )

    st.subheader("Climate Information")

    death_date = st.date_input(
        "Date of Death",
        value=date(2022, 1, 1),
        min_value=date(1900, 1, 1),
        max_value=date.today()
    )

    col5, col6 = st.columns(2)

    with col5:
        avg_temperature = st.number_input(
            "Average Temperature (°C)",
            value=22.0,
            format="%.2f"
        )

        min_temperature = st.number_input(
            "Minimum Temperature (°C)",
            value=19.0,
            format="%.2f"
        )

    with col6:
        max_temperature = st.number_input(
            "Maximum Temperature (°C)",
            value=28.0,
            format="%.2f"
        )

    precipitation = st.number_input(
        "Precipitation",
        value=2.0,
        format="%.4f"
    )

    submitted = st.form_submit_button(
        "Predict Classification",
        use_container_width=True
    )


# -----------------------------------
# 4. Generate prediction
# -----------------------------------

if submitted:

    if min_temperature > max_temperature:
        st.error(
            "Minimum temperature cannot exceed maximum temperature."
        )

    else:

        year = death_date.year
        month = death_date.month

        temperature_range = (
            max_temperature - min_temperature
        )

        month_sin = np.sin(2 * np.pi * month / 12)
        month_cos = np.cos(2 * np.pi * month / 12)

        input_data = pd.DataFrame([{
            "zone": zone,
            "gender": gender,
            "age": age,
            "avg_temperature": avg_temperature,
            "max_temperature": max_temperature,
            "min_temperature": min_temperature,
            "precipitation": precipitation,
            "latitude": latitude,
            "longitude": longitude,
            "location": location,
            "year": year,
            "month": month,
            "temperature_range": temperature_range,
            "month_sin": month_sin,
            "month_cos": month_cos
        }])

        # Preserve the original training feature order
        input_data = input_data[feature_columns]

        # Apply the fitted preprocessing
        processed_input = preprocessor.transform(input_data)

        # Predict probability and class
        probability = model.predict_proba(processed_input)[0, 1]
        prediction = int(probability >= 0.5)

        st.header("Prediction Result")

        if prediction == 1:
            st.success(
                "Predicted class: Climate-sensitive"
            )
        else:
            st.warning(
                "Predicted class: Not climate-sensitive"
            )

        st.metric(
            "Model-estimated probability of class 1",
            f"{probability:.2%}"
        )

        st.caption(
            "The classification uses a 0.5 probability threshold. "
            "The probability is a model output, not an individual's "
            "actual risk of death."
        )