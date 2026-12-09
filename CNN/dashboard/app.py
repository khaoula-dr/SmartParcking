
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# Configuration de la page
st.set_page_config(
    page_title="Smart Parking",
    page_icon="🚗",
    layout="wide"
)

# Chemin du modèle
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_model_bn.keras"

# Chargement du modèle
@st.cache_resource
def load_cnn_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_cnn_model()

# Interface
st.title("🚗 Smart Parking")
st.subheader("Système intelligent de détection des places de parking")

st.markdown("---")

st.write(
    "Bienvenue dans Smart Parking ! "
    "Cette application utilise un modèle CNN avec Batch Normalization "
    "pour détecter si une place de parking est libre ou occupée."
)

st.header("🔍 Détection de l'état d'une place")

uploaded_file = st.file_uploader(
    "Importer une image d'une place de parking",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Image importée", width=400)

    # Prétraitement de l'image
    image_resized = image.resize((64, 64))
    image_array = np.array(image_resized, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    # Prédiction
    if st.button("Analyser la place"):

        prediction = float(model.predict(image_array, verbose=0)[0][0])

        if prediction >= 0.5:
            st.error("🚗 Place OCCUPÉE")
            confidence = prediction * 100
        else:
            st.success("🅿️ Place LIBRE")
            confidence = (1 - prediction) * 100

        st.metric("Niveau de confiance", f"{confidence:.2f}%")
