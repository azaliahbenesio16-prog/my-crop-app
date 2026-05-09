import streamlit as st
import numpy as np
import joblib

@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    encoders = joblib.load("encoders.pkl")
    return model, encoders

model, encoders = load_model()

st.title("🌾 AgriTrack Crop Yield Predictor")
st.write("Predict crop yield using regression model")

# INPUTS

crop = st.selectbox("Crop Type", encoders["crop"].classes_)
seed = st.selectbox("Seed Type", encoders["seed"].classes_)
fertilizer = st.selectbox("Fertilizer Used", encoders["fert"].classes_)
pesticide = st.selectbox("Pesticide Type", encoders["pest"].classes_)
irrigation = st.selectbox("Irrigation Type", encoders["irr"].classes_)

hectares = st.number_input("Hectares", min_value=0.0, value=1.0)

planting_date = st.date_input("Planting Date")
harvest_date = st.date_input("Harvest Date")

# PREDICTION

if st.button("Predict Yield"):

    # Encode categorical values
    crop_val = encoders["crop"].transform([crop])[0]
    seed_val = encoders["seed"].transform([seed])[0]

    fert_val = encoders["fert"].transform([fertilizer])[0]
    pest_val = encoders["pest"].transform([pesticide])[0]
    irr_val = encoders["irr"].transform([irrigation])[0]

    # Convert dates to ordinal (same as training)
    plant_ordinal = planting_date.toordinal()
    harvest_ordinal = harvest_date.toordinal()

    # Create input array (ORDER MUST MATCH TRAINING)
    input_data = np.array([[
        crop_val,
        hectares,
        plant_ordinal,
        seed_val,
        fert_val,
        pest_val,
        irr_val,
        harvest_ordinal
    ]])

    # Prediction
    prediction = model.predict(input_data)[0]

    # Output
    st.success(f"🌱 Predicted Yield: {prediction:.2f} sacks")