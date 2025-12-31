import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Load PKL files
model = pickle.load(open("pistachio_model.pkl", "rb"))
label_encoder = pickle.load(open("label_encoder.pkl", "rb"))
features = pickle.load(open("features.pkl", "rb"))

st.set_page_config(page_title="Pistachio Classifier", layout="centered")

st.title("🥜 Pistachio Classification App")
st.write("Classify Pistachio as **Kirmizi** or **Siirt** using shape-based features")

st.subheader("Enter Pistachio Features")

# Input fields
user_input = {}
for feature in features:
    user_input[feature] = st.number_input(
        f"{feature}", min_value=0.0, value=0.0
    )

# Prediction
if st.button("Predict"):
    input_df = pd.DataFrame([user_input])
    
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)

    predicted_class = label_encoder.inverse_transform(prediction)[0]

    st.success(f"🌟 Predicted Class: **{predicted_class}**")
    st.write("### Prediction Confidence")
    st.write(f"Kirmizi Pistachio : {probability[0][0]:.2f}")
    st.write(f"Siirt Pistachio   : {probability[0][1]:.2f}")
