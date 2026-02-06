
import tensorflow as tf
from tensorflow.keras import layers, models
import os

# Define paths
base_dir = r"c:/Users/Edunet Foundation/OneDrive - Edunet Foundation/Documents/Image classification project/E - Waste/E waste data/modified-dataset"
train_dir = os.path.join(base_dir, 'train')
val_dir = os.path.join(base_dir, 'val')
model_save_path = r"c:/Users/Edunet Foundation/OneDrive - Edunet Foundation/Documents/Image classification project/E - Waste/Efficient_classify.keras"

# Parameters
BATCH_SIZE = 32
IMG_SIZE = (128, 128)
EPOCHS = 10 # Kept small for demonstration/debugging

print(f"Training on: {train_dir}")
print(f"Validating on: {val_dir}")

# Load datasets
train_dataset = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    shuffle=True,
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE
)

val_dataset = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    shuffle=True,
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE
)

# Optimize for performance
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
val_dataset = val_dataset.prefetch(buffer_size=AUTOTUNE)

# Data Augmentation
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
])

# Create Model
# Using EfficientNetV2B0 as base
base_model = tf.keras.applications.EfficientNetV2B0(
    input_shape=(128, 128, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False # Freeze base model initially

model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),
    data_augmentation,
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2),
    layers.Dense(10, activation='softmax') # 10 classes
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Train
print("Starting training...")
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS
)

# Save
print(f"Saving model to {model_save_path}")
model.save(model_save_path)
print("Model saved.")
