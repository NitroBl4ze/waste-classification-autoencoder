import streamlit as st
from keras.models import load_model
import cv2
import numpy as np
from PIL import Image
import tensorflow as tf

# --- Streamlit Page Setup ---
st.set_page_config(page_title="Autoencoder Waste Classifier", layout="wide")
st.title("♻️ Autoencoder-Based Waste Classification")
st.markdown(
    """
    This app uses a **Convolutional Autoencoder** to process video frames.
    - **Encoder:** Compresses the image into a latent representation.
    - **Decoder:** Reconstructs the image from features (Unsupervised).
    - **Classifier:** Predicts the waste type from the latent space (Supervised).
    """
)

# --- Load Model and Labels ---
@st.cache_resource
def load_ae_model():
    # Load your trained Autoencoder model
    # Note: Ensure you have trained and saved the model as 'autoencoder_model.h5'
    try:
        model = load_model("autoencoder_model.h5", compile=False)
        labels = [line.strip() for line in open("labels.txt", "r").readlines()]
        return model, labels
    except OSError:
        st.error("⚠️ Model file not found. Please train the 'model_architecture.py' code first.")
        return None, None

model, class_names = load_ae_model()

# --- Sidebar Controls ---
st.sidebar.header("⚙️ Controls")
run = st.sidebar.checkbox("Start Webcam")
camera_id = st.sidebar.selectbox("Select Camera", [0, 1], index=0)
show_latent = st.sidebar.checkbox("Show Reconstructed View", value=True)

# --- Layout ---
col1, col2 = st.columns(2)
with col1:
    st.subheader("📹 Live Feed")
    frame_placeholder = st.empty()
with col2:
    st.subheader("🧠 Autoencoder View")
    recon_placeholder = st.empty()

prediction_placeholder = st.empty()
confidence_placeholder = st.empty()

# --- Webcam Logic ---
camera = cv2.VideoCapture(camera_id)

while run and model is not None:
    ret, frame = camera.read()
    if not ret:
        st.error("❌ Unable to access camera.")
        break

    # 1. Preprocessing (Resize & Normalize)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(frame_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    
    # Normalize to [0, 1] for Autoencoders (Sigmoid output)
    image = np.asarray(resized, dtype=np.float32).reshape(1, 224, 224, 3)
    image = image / 255.0  

    # 2. Model Prediction
    # The model returns TWO outputs: [Reconstructed Image, Class Prediction]
    reconstructed, prediction = model.predict(image, verbose=0)

    # 3. Process Classification Output
    index = np.argmax(prediction)
    class_name = class_names[index]
    confidence_score = float(prediction[0][index])

    # 4. Process Reconstruction Output (for display)
    # Scale back to 0-255 for display
    recon_img = (reconstructed[0] * 255).astype(np.uint8)

    # --- Update UI ---
    frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
    
    if show_latent:
        recon_placeholder.image(recon_img, caption="Reconstructed by AE Decoder", channels="RGB", use_container_width=True)
    else:
        recon_placeholder.info("Enable 'Show Reconstructed View' in sidebar.")

    prediction_placeholder.markdown(f"### 🏷️ Predicted Class: `{class_name[2:].strip()}`")
    confidence_placeholder.progress(int(confidence_score * 100), text=f"Confidence: {confidence_score * 100:.1f}%")

else:
    camera.release()
    st.info("✅ Feed stopped.")