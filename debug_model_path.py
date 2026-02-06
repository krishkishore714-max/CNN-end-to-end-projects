
import os
import tensorflow as tf

model_path = r"c:/Users/Edunet Foundation/OneDrive - Edunet Foundation/Documents/Image classification project/E - Waste/Efficient_classify.keras"

print(f"Checking path: {model_path}")
print(f"Exists: {os.path.exists(model_path)}")

if os.path.exists(model_path):
    try:
        print("Attempting to load model...")
        model = tf.keras.models.load_model(model_path)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
else:
    print("Path does not exist.")
