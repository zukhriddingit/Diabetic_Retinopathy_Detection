from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from dr_detection.infer import predict_image


st.set_page_config(page_title="DR Detection", layout="centered")
st.title("Diabetic Retinopathy Detection")

config_path = st.text_input("Config", "configs/efficientnet_b0.json")
checkpoint_path = st.text_input("Checkpoint", "artifacts/efficientnet_b0/best_model.pt")
uploaded = st.file_uploader("Fundus image", type=["png", "jpg", "jpeg"])

if uploaded and Path(checkpoint_path).exists():
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as f:
        f.write(uploaded.read())
        temp_path = f.name

    st.image(temp_path, use_container_width=True)
    result = predict_image(config_path, checkpoint_path, temp_path)
    if not result["accepted"]:
        st.error("Image rejected by quality gate.")
        st.json(result["quality"])
    else:
        prediction = result["prediction"]
        st.metric("Prediction", prediction["class_name"])
        st.json(result)
elif uploaded:
    st.warning("Train a model first or point the app to an existing checkpoint.")
