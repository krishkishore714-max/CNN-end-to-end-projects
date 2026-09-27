import os
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models

base_dir = r"c:/Users/Edunet Foundation/OneDrive - Edunet Foundation/Documents/Image classification project/E - Waste/E waste data/modified-dataset"
train_dir = os.path.join(base_dir, 'train')
val_dir = os.path.join(base_dir, 'val')
model_save_path = r"c:/Users/Edunet Foundation/OneDrive - Edunet Foundation/Documents/Image classification project/E - Waste/Efficient_classify.keras"

BATCH_SIZE = 32
IMG_SIZE = (128, 128)
EPOCHS = 20

print(f"Training on: {train_dir}")
print(f"Validating on: {val_dir}")

class_names = sorted([p.name for p in Path(train_dir).iterdir() if p.is_dir()])
class_to_idx = {name: idx for idx, name in enumerate(class_names)}
train_counts = {name: len(list((Path(train_dir) / name).glob('*.*'))) for name in class_names}
class_weights = {
    class_to_idx[name]: (sum(train_counts.values()) / (len(class_names) * count))
    for name, count in train_counts.items()
}
print('Class weights:', class_weights)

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

AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.map(
    lambda x, y: (tf.keras.applications.efficientnet_v2.preprocess_input(x), y),
    num_parallel_calls=AUTOTUNE,
)
val_dataset = val_dataset.map(
    lambda x, y: (tf.keras.applications.efficientnet_v2.preprocess_input(x), y),
    num_parallel_calls=AUTOTUNE,
)
train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
val_dataset = val_dataset.prefetch(buffer_size=AUTOTUNE)

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

base_model = tf.keras.applications.EfficientNetV2B0(
    input_shape=(128, 128, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = True
for layer in base_model.layers[:100]:
    layer.trainable = False

model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),
    data_augmentation,
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2),
    layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['Accuracy']
)

model.summary()

early = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

print("Starting fine-tuning with class-weight balancing...")
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[early]
)

print(f"Saving model to {model_save_path}")
model.save(model_save_path)
print("Model saved.")
print("Training accuracy history:", history.history.get('accuracy'))
print("Validation accuracy history:", history.history.get('val_accuracy'))

