import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2

# ---------------- CONFIG ----------------
BASE_DIR = r"C:\Users\hp\OneDrive\Desktop\img class\training\animals"

IMG_SIZE = (150, 150)
BATCH_SIZE = 32
EPOCHS = 30  # Increased epochs (early stopping will prevent overfitting)

# ---------------- DATASET ----------------
train_ds = keras.utils.image_dataset_from_directory(
    BASE_DIR,
    labels="inferred",
    label_mode="categorical",
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    shuffle=True,
    validation_split=0.2,
    subset="training",
    seed=123
)

val_ds = keras.utils.image_dataset_from_directory(
    BASE_DIR,
    labels="inferred",
    label_mode="categorical",
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    shuffle=False,  # Don't shuffle validation
    validation_split=0.2,
    subset="validation",
    seed=123
)

class_names = train_ds.class_names
num_classes = len(class_names)
print("Classes:", class_names)

# ---------------- DATA AUGMENTATION ----------------
# This helps the model generalize better by creating variations of images
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2),
])

# ---------------- PERFORMANCE ----------------
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# ---------------- TRANSFER LEARNING MODEL ----------------
# Using pretrained MobileNetV2 (trained on ImageNet) for better accuracy
base_model = MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,  # Remove the classification head
    weights="imagenet"  # Use pretrained weights
)

# Freeze the base model (don't retrain it initially)
base_model.trainable = False

model = keras.Sequential([
    layers.Rescaling(1./255, input_shape=IMG_SIZE + (3,)),
    data_augmentation,  # Apply augmentation
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.5),  # Increased dropout to prevent overfitting
    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ---------------- CALLBACKS ----------------
# Stop training when validation accuracy stops improving
early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_accuracy",
    patience=5,
    restore_best_weights=True
)

# Reduce learning rate when stuck
reduce_lr = keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.2,
    patience=3,
    min_lr=1e-6
)

# ---------------- TRAIN ----------------
print("\n--- Phase 1: Training with frozen base model ---")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stopping, reduce_lr]
)

# ---------------- FINE-TUNING ----------------
# Unfreeze the base model and train with a lower learning rate
print("\n--- Phase 2: Fine-tuning the entire model ---")
base_model.trainable = True

# Recompile with a much lower learning rate
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Continue training
history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=[early_stopping, reduce_lr]
)

# ---------------- FINAL EVALUATION ----------------
val_loss, val_acc = model.evaluate(val_ds)
print(f"\n{'='*50}")
print(f"FINAL VALIDATION ACCURACY: {val_acc * 100:.2f}%")
print(f"FINAL VALIDATION LOSS: {val_loss:.4f}")
print(f"{'='*50}")

# ---------------- SAVE MODEL ----------------
model.save("cat_dog_model.keras")
print("\nModel saved as cat_dog_model.keras")
