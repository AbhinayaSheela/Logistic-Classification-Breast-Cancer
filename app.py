import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Cancer Classifier", layout="centered")

st.title("🧬 Breast Cancer Prediction App")

# Load dataset
df = pd.read_csv("breast-cancer.csv")

# Clean data
df = df.drop(columns=["id"], errors="ignore")
df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

# Use ONLY 3 features
features = ["radius_mean", "texture_mean", "perimeter_mean"]

X = df[features]
y = df["diagnosis"]

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression()
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))

st.success(f"🎯 Model Accuracy: {accuracy:.2f}")

st.subheader("🔍 Enter Tumor Details")

radius = st.number_input("Radius Mean", value=14.0)
texture = st.number_input("Texture Mean", value=20.0)
perimeter = st.number_input("Perimeter Mean", value=90.0)

if st.button("🔮 Predict"):
    input_data = np.array([[radius, texture, perimeter]])
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        st.error("🔴 Malignant Tumor (Cancer Detected)")
    else:
        st.success("🟢 Benign Tumor (No Cancer)")