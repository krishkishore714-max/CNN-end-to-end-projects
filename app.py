
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model

from PIL import Image
import numpy as np
import os

# --- Page Config ---
st.set_page_config(
    page_title="E-Waste Classification & Disposal",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for "Good Visuals" ---
st.markdown("""
    <style>
    /* Main Background */
    .stApp {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        color: #ffffff;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #1c2833;
        color: #ffffff;
    }
    
    /* Header Styling */
    .main-header {
        background: linear-gradient(90deg, #00b4db 0%, #0083b0 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
        margin-bottom: 2rem;
    }
    
    /* Button Styling */
    .stButton>button {
        background-color: #00b4db;
        color: white;
        border-radius: 25px;
        padding: 10px 30px;
        font-weight: 600;
        border: none;
        transition: all 0.3s ease;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #0083b0;
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,229,255,0.4);
    }
    
    /* Card Styling */
    .result-card {
        background-color: #34495e;
        padding: 25px;
        border-radius: 15px;
        box-shadow: 0 10px 20px rgba(0,0,0,0.2);
        margin-top: 20px;
        border-left: 5px solid #00b4db;
        color: #ecf0f1;
    }
    
    /* Success Message */
    .stSuccess {
        background-color: #1e3a29;
        color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 10px;
    }
    
    /* Text Inputs */
    .stTextInput>div>div>input {
        background-color: #2c3e50;
        color: white;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3209/3209956.png", width=80) 
    st.markdown("## ♻️ Eco-Smart E-Waste")
    st.caption("AI-Powered Classification")
    st.markdown("---")
    
    st.markdown("### 🛠️ How it works")
    st.markdown("""
    1. **Upload** or **Paste** an image.
    2. **AI Analysis** identifies the device.
    3. **View Result** instantly.
    """)
    st.markdown("---")
    st.markdown("**Classes:** Battery, Keyboard, Microwave, Mobile, Mouse, PCB, Player, Printer, Television, Washing Machine")

# --- Model Loading ---
@st.cache_resource
def get_model():
    model_path = "Efficient_classify.keras"
    if not os.path.exists(model_path):
        return None
    try:
        model = load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# --- Main App Logic ---
st.markdown('<div class="main-header"><h1>🌱 E-Waste Classification Assistant</h1><p>Upload or paste an image to identify e-waste item</p></div>', unsafe_allow_html=True)

model = get_model()

if model is None:
    st.error("❌ Model file not found. Please ensure 'Efficient_classify.keras' is in the correct directory.")
    st.stop()

class_names = [
    "Battery", "Keyboard", "Microwave", "Mobile", "Mouse", 
    "PCB", "Player", "Printer", "Television", "Washing Machine"
]

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("📷 Upload Image")
    uploaded_file = st.file_uploader("Choose or Paste an e-waste image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Preview", use_column_width=True, channels="RGB")
        
        # Preprocessing
        img = image.resize((128, 128))
        img_array = np.array(img)
        img_array = np.expand_dims(img_array, axis=0) # Batch dimension
        # Note: EfficientNet usually expects 0-255 inputs if preprocessing is built-in.
        # Assuming model handles rescaling. If predictions are wrong, try dividing by 255.0

prediction = None
confidence = 0

with col2:
    if uploaded_file:
        st.subheader("📊 Analysis")
        
        if st.button("🚀 Identify"):
            with st.spinner("Processing image with AI..."):
                try:
                    preds = model.predict(img_array)
                    score = tf.nn.softmax(preds[0]) # Softmax if not already applied
                    
                    if np.max(preds) > 1.0: # Likely logits
                         score = tf.nn.softmax(preds[0])
                    else:
                        score = preds[0]

                    class_idx = np.argmax(score)
                    prediction = class_names[class_idx]
                    confidence = 100 * np.max(score)
                    
                    st.success(f"**Identified:** {prediction}")
                    st.progress(int(confidence))
                    st.caption(f"Confidence Level: {confidence:.2f}%")
                    
                except Exception as e:
                    st.error(f"Prediction failed: {e}")
