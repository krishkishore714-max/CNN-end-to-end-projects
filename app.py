import os
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.models import load_model

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "Efficient_classify.keras"
CLASS_NAMES = [
    "Battery", "Keyboard", "Microwave", "Mobile", "Mouse",
    "PCB", "Player", "Printer", "Television", "Washing Machine"
]

st.session_state.setdefault("prediction", None)
st.session_state.setdefault("confidence", 0.0)
st.session_state.setdefault("last_uploaded_signature", None)

st.set_page_config(
    page_title="E-Waste Classification & Disposal",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    :root {
        --bg-dark: #07141f;
        --bg-panel: rgba(13, 31, 44, 0.8);
        --card: rgba(17, 42, 59, 0.85);
        --card-strong: rgba(20, 53, 72, 0.92);
        --accent: #36d1dc;
        --accent-2: #5b86e5;
        --success: #27ae60;
        --text: #edf6ff;
        --muted: #b7d0e5;
        --shadow: rgba(0, 0, 0, 0.35);
    }

    .stApp {
        background: radial-gradient(circle at top left, rgba(54, 209, 220, 0.18), transparent 30%),
                    radial-gradient(circle at right, rgba(91, 134, 229, 0.2), transparent 35%),
                    linear-gradient(135deg, #07141f 0%, #0d1d2b 38%, #102c3b 100%);
        color: var(--text);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(15, 28, 38, 0.98), rgba(10, 20, 28, 0.96));
        color: var(--text);
        border-right: 1px solid rgba(255,255,255,0.08);
    }

    .main-header {
        background: linear-gradient(120deg, rgba(54, 209, 220, 0.18), rgba(91, 134, 229, 0.25));
        border: 1px solid rgba(255,255,255,0.1);
        padding: 2rem 2.2rem;
        border-radius: 22px;
        color: white;
        text-align: center;
        box-shadow: 0 18px 35px rgba(0,0,0,0.25);
        margin-bottom: 1.5rem;
        backdrop-filter: blur(12px);
        position: relative;
        overflow: hidden;
    }

    .main-header::before {
        content: "";
        position: absolute;
        inset: -30% auto auto -10%;
        width: 200px;
        height: 200px;
        background: rgba(255,255,255,0.08);
        border-radius: 50%;
        filter: blur(10px);
    }

    .main-header h1 {
        margin: 0;
        font-size: clamp(2rem, 4vw, 3rem);
        font-weight: 800;
        letter-spacing: 0.02em;
    }

    .main-header p {
        margin: 0.5rem 0 0;
        font-size: 1.05rem;
        color: var(--muted);
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        background: rgba(39, 174, 96, 0.12);
        color: #dfffe9;
        border: 1px solid rgba(39, 174, 96, 0.35);
        border-radius: 999px;
        padding: 0.5rem 0.9rem;
        font-weight: 600;
        margin-top: 1rem;
    }

    .status-pill::before {
        content: "";
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: #3bd97e;
        box-shadow: 0 0 14px rgba(59, 217, 126, 0.7);
    }

    .feature-card {
        background: rgba(255,255,255,0.02);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 1rem;
        margin: 0.5rem 0;
    }

    .upload-card, .result-card {
        background: linear-gradient(180deg, rgba(17, 42, 59, 0.9), rgba(12, 28, 38, 0.95));
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 20px;
        padding: 1.2rem;
        box-shadow: 0 16px 30px rgba(0,0,0,0.18);
    }

    .upload-card {
        margin-top: 0.8rem;
    }

    .metric-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.75rem;
        margin-top: 1rem;
    }

    .metric-box {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 0.9rem 0.85rem;
        text-align: center;
    }

    .metric-box strong {
        display: block;
        color: var(--accent);
        font-size: 1.3rem;
        margin-bottom: 0.2rem;
    }

    .stButton>button {
        background: linear-gradient(90deg, var(--accent) 0%, var(--accent-2) 100%);
        color: white;
        border-radius: 12px;
        padding: 0.8rem 1.2rem;
        font-weight: 700;
        border: none;
        transition: all 0.25s ease;
        width: 100%;
        box-shadow: 0 10px 20px rgba(54, 209, 220, 0.25);
    }

    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 14px 24px rgba(91, 134, 229, 0.35);
    }

    .stFileUploader > section {
        background: rgba(255,255,255,0.02);
        border: 1px dashed rgba(255,255,255,0.18);
        border-radius: 18px;
        padding: 0.75rem;
    }

    .stImage img {
        border-radius: 18px;
        box-shadow: 0 12px 25px rgba(0,0,0,0.25);
    }

    .result-card {
        margin-top: 1rem;
    }

    .result-label {
        font-size: 0.8rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--muted);
    }

    .result-title {
        font-size: 2rem;
        font-weight: 800;
        margin: 0.4rem 0;
        color: #ffffff;
    }

    .result-sub {
        color: var(--muted);
        margin-bottom: 0.8rem;
    }

    .confidence-bar {
        width: 100%;
        height: 14px;
        background: rgba(255,255,255,0.08);
        border-radius: 999px;
        overflow: hidden;
        margin-top: 0.7rem;
    }

    .confidence-bar span {
        display: block;
        height: 100%;
        border-radius: inherit;
        background: linear-gradient(90deg, #36d1dc, #5b86e5, #7f6dff);
        box-shadow: 0 0 18px rgba(91, 134, 229, 0.45);
    }

    .stSuccess {
        background: rgba(39, 174, 96, 0.12);
        color: #dfffe9;
        border: 1px solid rgba(39, 174, 96, 0.4);
        border-radius: 12px;
    }

    .stAlert {
        border-radius: 12px;
    }

    .stTextInput>div>div>input {
        background-color: rgba(12, 28, 38, 0.9);
        color: white;
        border-radius: 12px;
        border: 1px solid rgba(255,255,255,0.1);
    }

    .info-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(54, 209, 220, 0.08);
        border: 1px solid rgba(54, 209, 220, 0.2);
        color: #dffcff;
        border-radius: 999px;
        padding: 0.45rem 0.8rem;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }

    .mini-stats {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.6rem;
        margin-top: 0.8rem;
    }

    .mini-stat {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 0.7rem 0.8rem;
        text-align: center;
    }

    .mini-stat strong {
        display: block;
        font-size: 1.1rem;
        color: var(--accent);
    }

    .action-row {
        display: flex;
        gap: 0.6rem;
        margin-top: 0.8rem;
        flex-wrap: wrap;
    }
    </style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3209/3209956.png", width=88)
    st.markdown("## ♻️ Eco-Smart E-Waste")
    st.caption("AI-Powered Classification")
    st.markdown("---")

    st.markdown("""
    <div class="feature-card">
        <strong>🧠 Smart detection</strong><br>
        Identifies waste items from a single uploaded image.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🛠️ How it works")
    st.markdown("""
    1. **Upload** an image.
    2. **Run AI analysis**.
    3. **See the detected item** and confidence score.
    """)

    st.markdown("---")
    st.markdown("**Classes:** Battery, Keyboard, Microwave, Mobile, Mouse, PCB, Player, Printer, Television, Washing Machine")

@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        st.error(f"Model file not found at: {MODEL_PATH}")
        return None
    try:
        model = load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


def preprocess_for_model(image: Image.Image):
    img = image.resize((128, 128)).convert("RGB")
    img_array = np.array(img, dtype=np.float32)
    img_array = tf.keras.applications.efficientnet_v2.preprocess_input(img_array)
    return np.expand_dims(img_array, axis=0)

st.markdown('''
<div class="main-header">
    <h1>🌱 E-Waste Classification Assistant</h1>
    <p>Upload a product image and let the AI identify the e-waste item in seconds.</p>
    <div class="status-pill">Live classification ready</div>
    <div class="info-chip">10-class model • EfficientNetV2B0</div>
</div>
''', unsafe_allow_html=True)

model = get_model()

if model is None:
    st.error("❌ Model file not found. Please ensure 'Efficient_classify.keras' is stored in the project folder.")
    st.stop()

col1, col2 = st.columns([1.15, 0.85], gap="large")

with col1:
    st.markdown('<div class="upload-card"><h3>📷 Upload Image</h3></div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose an image from your device...",
        type=["jpg", "jpeg", "png"],
        key="image_upload",
        help="Upload a clear product image for classification."
    )

    current_image = None
    current_img_array = None

    if uploaded_file is not None:
        try:
            current_image = Image.open(uploaded_file).convert("RGB")
            file_signature = (
                getattr(uploaded_file, "name", ""),
                getattr(uploaded_file, "size", 0),
                hash(uploaded_file.getvalue()),
            )

            if st.session_state.get("last_uploaded_signature") != file_signature:
                st.session_state["prediction"] = None
                st.session_state["confidence"] = 0.0
                st.session_state["last_uploaded_signature"] = file_signature
        except Exception as e:
            st.error(f"Unable to open the uploaded image: {e}")
            st.session_state["prediction"] = None
            st.session_state["confidence"] = 0.0
            st.session_state["last_uploaded_signature"] = None

    if current_image is not None:
        st.image(current_image, caption=f"Preview: {uploaded_file.name}", width="stretch")
        current_img_array = preprocess_for_model(current_image)

        st.markdown("""
        <div class="metric-grid">
            <div class="metric-box"><strong>10</strong>Classes</div>
            <div class="metric-box"><strong>AI</strong>Powered</div>
            <div class="metric-box"><strong>Fast</strong>Results</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("Upload a product photo to begin the classification workflow.")

with col2:
    st.markdown('<div class="upload-card"><h3>📊 Analysis</h3></div>', unsafe_allow_html=True)

    action_row = st.columns([1, 1])
    with action_row[0]:
        if current_image is not None and st.button("🚀 Identify this item", use_container_width=True):
            with st.spinner("Processing image with AI..."):
                try:
                    preds = model.predict(current_img_array, verbose=0)
                    probs = np.asarray(preds[0], dtype=np.float32)

                    class_idx = int(np.argmax(probs))
                    st.session_state["prediction"] = CLASS_NAMES[class_idx]
                    st.session_state["confidence"] = float(100 * np.max(probs))
                except Exception as e:
                    st.session_state["prediction"] = None
                    st.session_state["confidence"] = 0.0
                    st.error(f"Prediction failed: {e}")

    with action_row[1]:
        if st.button("↺ Reset", use_container_width=True):
            st.session_state["prediction"] = None
            st.session_state["confidence"] = 0.0
            st.session_state["last_uploaded_signature"] = None
            st.rerun()

    if st.session_state["prediction"] is not None:
        prediction = st.session_state["prediction"]
        confidence = st.session_state["confidence"]
        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">Detected Item</div>
            <div class="result-title">{prediction}</div>
            <div class="result-sub">Model confidence: {confidence:.2f}%</div>
            <div class="confidence-bar"><span style="width: {confidence:.2f}%"></span></div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="result-card">
            <div class="result-label">Waiting</div>
            <div class="result-title">No image yet</div>
            <div class="result-sub">Upload an image and click identify to begin classification.</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.caption("Model classes: Battery, Keyboard, Microwave, Mobile, Mouse, PCB, Player, Printer, Television, Washing Machine")

