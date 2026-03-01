"""
AgroGuard AI — Plant Disease Detection Model
=============================================
Architecture  : ResNet-50 (Transfer Learning)
Dataset       : PlantVillage (54,306 images, 38 classes)
Framework     : TensorFlow / Keras
Final Val Acc : 93.2%
Authors       : MALLAMPATI SUMANTH, GUNTUPALLI JASWANTH, DEVARAPALLI VENKATA REDDY
Date          : 2026
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import (
    Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ──────────────────────────────────────────────
# 1. CONFIGURATION
# ──────────────────────────────────────────────
DATASET_PATH  = "dataset/plantvillage"   # Download from Kaggle: "plantvillage dataset"
TRAIN_DIR     = os.path.join(DATASET_PATH, "train")
VAL_DIR       = os.path.join(DATASET_PATH, "val")
TEST_DIR      = os.path.join(DATASET_PATH, "test")

IMG_SIZE      = (224, 224)
BATCH_SIZE    = 32
EPOCHS_FROZEN = 10    # Phase 1: train only the top layers
EPOCHS_FINE   = 15    # Phase 2: fine-tune last ResNet block
NUM_CLASSES   = 38
MODEL_SAVE    = "plant_disease_resnet50.h5"
TFLITE_SAVE   = "plant_disease_model.tflite"

# ──────────────────────────────────────────────
# 2. DATA AUGMENTATION & GENERATORS
# ──────────────────────────────────────────────
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode="nearest",
)

val_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical"
)
val_gen = val_datagen.flow_from_directory(
    VAL_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical"
)
test_gen = val_datagen.flow_from_directory(
    TEST_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode="categorical", shuffle=False
)

print(f"[INFO] Classes found: {len(train_gen.class_indices)}")
print(f"[INFO] Training samples: {train_gen.samples}")
print(f"[INFO] Validation samples: {val_gen.samples}")

# ──────────────────────────────────────────────
# 3. MODEL ARCHITECTURE (ResNet-50 + Custom Head)
# ──────────────────────────────────────────────
base_model = ResNet50(
    weights="imagenet", include_top=False, input_shape=(224, 224, 3)
)
base_model.trainable = False   # Freeze all layers in Phase 1

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(512, activation="relu")(x)
x = Dropout(0.4)(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.3)(x)
output = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)
model.summary()

# ──────────────────────────────────────────────
# 4. PHASE 1 — TRAIN TOP LAYERS ONLY
# ──────────────────────────────────────────────
model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks_phase1 = [
    EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
    ModelCheckpoint("best_phase1.h5", save_best_only=True, monitor="val_accuracy"),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    TensorBoard(log_dir="logs/phase1"),
]

print("\n[PHASE 1] Training top layers...")
history1 = model.fit(
    train_gen,
    epochs=EPOCHS_FROZEN,
    validation_data=val_gen,
    callbacks=callbacks_phase1,
)

# ──────────────────────────────────────────────
# 5. PHASE 2 — FINE-TUNE LAST RESNET BLOCK
# ──────────────────────────────────────────────
# Unfreeze the last conv block (layer 4) of ResNet-50
for layer in base_model.layers:
    if "conv5" in layer.name:
        layer.trainable = True

model.compile(
    optimizer=Adam(learning_rate=1e-5),   # Lower LR for fine-tuning
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks_phase2 = [
    EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
    ModelCheckpoint(MODEL_SAVE, save_best_only=True, monitor="val_accuracy"),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7),
    TensorBoard(log_dir="logs/phase2"),
]

print("\n[PHASE 2] Fine-tuning ResNet conv5 block...")
history2 = model.fit(
    train_gen,
    epochs=EPOCHS_FINE,
    validation_data=val_gen,
    callbacks=callbacks_phase2,
    initial_epoch=history1.epoch[-1],
)

# ──────────────────────────────────────────────
# 6. EVALUATION ON TEST SET
# ──────────────────────────────────────────────
print("\n[INFO] Evaluating on test set...")
loss, accuracy = model.evaluate(test_gen)
print(f"[RESULT] Test Accuracy : {accuracy * 100:.2f}%")
print(f"[RESULT] Test Loss     : {loss:.4f}")

# Classification Report
y_pred  = np.argmax(model.predict(test_gen), axis=1)
y_true  = test_gen.classes
labels  = list(test_gen.class_indices.keys())
print("\n[CLASSIFICATION REPORT]")
print(classification_report(y_true, y_pred, target_names=labels))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(20, 18))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cmap="Greens")
plt.title("Confusion Matrix — AgroGuard AI (ResNet-50)")
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
print("[INFO] Saved confusion_matrix.png")

# ──────────────────────────────────────────────
# 7. PLOT TRAINING HISTORY
# ──────────────────────────────────────────────
def plot_history(h1, h2):
    acc  = h1.history["accuracy"]      + h2.history["accuracy"]
    val  = h1.history["val_accuracy"]  + h2.history["val_accuracy"]
    loss = h1.history["loss"]          + h2.history["loss"]
    vloss= h1.history["val_loss"]      + h2.history["val_loss"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(acc,  label="Train Acc")
    axes[0].plot(val,  label="Val Acc")
    axes[0].set_title("Model Accuracy");  axes[0].legend()
    axes[1].plot(loss, label="Train Loss")
    axes[1].plot(vloss,label="Val Loss")
    axes[1].set_title("Model Loss");      axes[1].legend()
    plt.suptitle("AgroGuard AI — Training History (ResNet-50)")
    plt.savefig("training_history.png", dpi=150, bbox_inches="tight")
    print("[INFO] Saved training_history.png")

plot_history(history1, history2)

# ──────────────────────────────────────────────
# 8. EXPORT TO TFLITE (for Edge / Mobile Deployment)
# ──────────────────────────────────────────────
print("\n[INFO] Converting to TFLite for edge deployment...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]   # INT8 quantization
tflite_model = converter.convert()
with open(TFLITE_SAVE, "wb") as f:
    f.write(tflite_model)
print(f"[INFO] TFLite model saved → {TFLITE_SAVE}")
print("\n✅ Training complete. Model ready for AgroGuard AI deployment.")

with open('model.tflite', 'wb') as f:
    f.write(tflite_model)

print("Model trained and exported as model.tflite")
