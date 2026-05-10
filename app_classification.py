import streamlit as st
import numpy as np
import joblib
import pandas as pd

# LOAD MODEL + ENCODERS
@st.cache_resource
def load_model():
    model = joblib.load("classification_model.pkl")
    encoders = joblib.load("classification_encoders.pkl")
    return model, encoders

model, encoders = load_model()

st.title("🌾 AgriTrack - Yield Category Classifier")
st.write("Predict whether yield is Low / Medium / High")

# INPUTS
crop = st.selectbox("Crop Type", encoders["CropType"].classes_)
seed = st.selectbox("Seed Type", encoders["SeedType"].classes_)
fertilizer = st.selectbox("Fertilizer Used", encoders["FertilizerUsed"].classes_)
pesticide = st.selectbox("Pesticide Type", encoders["PesticideType"].classes_)
irrigation = st.selectbox("Irrigation", encoders["Irrigation"].classes_)

hectares = st.number_input("Hectares", min_value=0.0, value=1.0)

# SAFE ENCODING
def encode(col, value):
    if value not in encoders[col].classes_:
        st.error(f"Invalid value: {value}")
        st.stop()
    return encoders[col].transform([value])[0]

# PREDICTION
if st.button("Predict Yield Category"):

    input_data = pd.DataFrame([[
        encode("CropType", crop),
        hectares,
        encode("SeedType", seed),
        encode("FertilizerUsed", fertilizer),
        encode("PesticideType", pesticide),
        encode("Irrigation", irrigation)
    ]], columns=[
        "CropType",
        "Hectares",
        "SeedType",
        "FertilizerUsed",
        "PesticideType",
        "Irrigation"
    ])

    pred = model.predict(input_data)[0]

    result = encoders["target"].inverse_transform([pred])[0]

    st.success(f"🌾 Predicted Yield Category: {result}")