
import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.utils.class_weight import compute_class_weight

# =====================================
# 1. CONFIGURATION
# =====================================

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20
NUM_CLASSES = 8

TRAIN_CSV = "dataset/processed/train.csv"
VAL_CSV = "dataset/processed/validation.csv"

os.makedirs("models", exist_ok=True)
os.makedirs("graphs", exist_ok=True)

print("\n========== CNN MODEL TRAINING ==========")

# =====================================
# 2. LOAD CSV FILES
# =====================================

train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)

class_names = sorted(train_df["label"].unique())

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Classes:", class_names)

assert len(class_names) == NUM_CLASSES

# =====================================
# 3. IMAGE LOADING
# =====================================

def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMAGE_SIZE)

    image = tf.cast(image, tf.float32) / 255.0

    return image, label

def create_dataset(df, training=False):

    dataset = tf.data.Dataset.from_tensor_slices(
        (
            df["image_path"].values,
            df["encoded_label"].values.astype(np.int32)
        )
    )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if training:
        dataset = dataset.shuffle(
            1000,
            seed=42
        )

    dataset = dataset.batch(BATCH_SIZE)

    return dataset.prefetch(tf.data.AUTOTUNE)

train_ds = create_dataset(train_df, training=True)
val_ds = create_dataset(val_df)

# =====================================
# 4. CLASS WEIGHTS
# =====================================

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(NUM_CLASSES),
    y=train_df["encoded_label"].values
)

class_weights = {
    i: float(weight)
    for i, weight in enumerate(weights)
}

print("\nClass weights:", class_weights)

# =====================================
# 5. DATA AUGMENTATION
# =====================================

augmentation = tf.keras.Sequential([

    tf.keras.layers.RandomFlip("horizontal"),

    tf.keras.layers.RandomRotation(0.15),

    tf.keras.layers.RandomZoom(0.15),

    tf.keras.layers.RandomContrast(0.15)

])

# =====================================
# 6. BUILD CNN MODEL
# =====================================

model = tf.keras.Sequential([

    tf.keras.Input(shape=(224, 224, 3)),

    augmentation,

    tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(
        128, (3, 3), activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(
        256, (3, 3), activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        256, activation="relu"
    ),

    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(
        NUM_CLASSES, activation="softmax"
    )
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\n========== MODEL SUMMARY ==========")

model.summary()

# =====================================
# 7. CALLBACKS
# =====================================

callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        "models/best_plant_disease.keras",
        monitor="val_loss",
        save_best_only=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2
    )
]

# =====================================
# 8. MODEL TRAINING
# =====================================

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# =====================================
# 9. SAVE MODEL
# =====================================

model.save("models/plant_disease_model.keras")

# =====================================
# 10. ACCURACY GRAPH
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("CNN Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.savefig("graphs/model_accuracy.png")
plt.show()

# =====================================
# 11. LOSS GRAPH
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("CNN Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.savefig("graphs/model_loss.png")
plt.show()

print("\nCNN training completed successfully!")