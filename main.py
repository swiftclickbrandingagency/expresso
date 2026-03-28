# app.py
# pip install streamlit pandas numpy scikit-learn joblib

import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model.pkl")
encoders = joblib.load("encoders.pkl")       # LabelEncoders for categorical columns
feature_names = joblib.load("features.pkl")  # Columns order during training

st.title("Expresso Churn Prediction")
st.write("Fill in the user data to predict churn probability")

num_cols = [
    "TENURE", "MONTANT", "FREQUENCE_RECH", "REVENUE",
    "ARPU_SEGMENT", "FREQUENCE", "DATA_VOLUME",
    "ON_NET", "ORANGE", "TIGO", "ZONE1", "ZONE2",
    "MRG", "REGULARITY", "FREQ_TOP_PACK"
]

cat_cols = list(encoders.keys())  

inputs = {}

st.subheader("Numeric Inputs")
for col in num_cols:
    inputs[col] = st.number_input(f"{col}", value=0.0)

st.subheader("Categorical Inputs")
for col in cat_cols:
    le = encoders[col]
    categories = le.classes_.tolist()
    selected = st.selectbox(f"{col}", categories)
    inputs[col] = selected

if st.button("Predict Churn"):
    input_df = pd.DataFrame([inputs])

    for col in cat_cols:
        le = encoders[col]
        input_df[col] = le.transform(input_df[col].astype(str))

    # Reorder columns to match training
    input_df = input_df[feature_names]

    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    st.write(f"**Churn Prediction:** {'Yes' if pred==1 else 'No'}")
    st.write(f"**Churn Probability:** {prob:.2f}")