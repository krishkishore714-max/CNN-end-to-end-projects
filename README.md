# 🌱 Eco-Smart E-Waste Classifier

This project classifies e-waste into 10 categories using a transfer-learning model based on EfficientNetV2B0 and an interactive Streamlit frontend.

## Features
- Upload an image and classify it instantly
- Supports 10 waste categories:
  - Battery
  - Keyboard
  - Microwave
  - Mobile
  - Mouse
  - PCB
  - Player
  - Printer
  - Television
  - Washing Machine
- Uses EfficientNetV2B0 transfer learning
- Includes a cleaned Streamlit interface for real-time classification

## Tech stack
- TensorFlow / Keras
- Streamlit
- PIL
- NumPy

## Project files
- `app.py` — Streamlit app
- `train_model.py` — training script
- `Efficient_classify.keras` — trained model
- `requirements.txt` — dependency list

## Run locally
1. Create a virtual environment and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the app:
   ```bash
   streamlit run app.py
   ```

## Notes
- The dataset folder and notebook are intentionally excluded from GitHub and should remain local for training.
- The model accuracy is verified using the project test set and the same EfficientNetV2 preprocessing pipeline used in inference.

## 🔗 Live Demo
[Try the Streamlit App](https://e-waste-project-lsdqjr7gnzcbnhjdmm3kn6.streamlit.app/)
