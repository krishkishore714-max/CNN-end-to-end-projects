
# 🌱 Eco-Smart E-Waste Classifier

This is an end-to-end Deep Learning project that classifies E-Waste into 10 different categories using Transfer Learning (EfficientNetV2B0). The project is deployed as an interactive web application using Streamlit.

## 🚀 Features
- **Instant Classification:** Upload or Paste an image to instantly identify the type of e-waste.
- **10 Categories Supported:** Battery, Keyboard, Microwave, Mobile, Mouse, PCB, Player, Printer, Television, Washing Machine.
- **Transfer Learning:** Custom trained EfficientNetV2B0 model for high accuracy.
- **Modern UI:** Clean, dark-themed interface built with Streamlit.

## 🛠️ Tech Stack
- **Deep Learning:** TensorFlow, Keras (EfficientNetV2B0)
- **Frontend:** Streamlit
- **Image Processing:** PIL (Pillow), NumPy
- **Deployment:** Streamlit Cloud

## 📦 Components
- `app.py`: Main Streamlit application.
- `Efficient_classify.keras`: The trained Keras model.
- `train_model.py`: Script used for training the model.
- `requirements.txt`: List of dependencies.

## 🏃‍♂️ How to Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com/krishkishore714-max/CNN-end-to-end-projects.git
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```

## 🤝 Contributing
Feel free to open an issue or submit a pull request if you have suggestions for improvements!

deployed app link -: https://e-waste-project-lsdqjr7gnzcbnhjdmm3kn6.streamlit.app/

