
import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

# =====================================
# 1. CONFIGURATION
# =====================================

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

TRAIN_CSV = "dataset/processed/train.csv"
CLASS_CSV = "dataset/processed/class_mapping.csv"

os.makedirs("graphs", exist_ok=True)

print("\n========== DATA AUGMENTATION ==========")

# =====================================
# 2. LOAD TRAINING DATA
# =====================================

train_df = pd.read_csv(TRAIN_CSV)
class_df = pd.read_csv(CLASS_CSV)

class_names = class_df.sort_values(
    "class_index"
)["class_name"].tolist()

print("Total training images:", len(train_df))
print("Total classes:", len(class_names))

print("\nClass names:")
for name in class_names:
    print(name)

assert len(class_names) == 8, "Expected 8 disease classes!"

# =====================================
# 3. CREATE TENSORFLOW DATASET
# =====================================

image_paths = train_df["image_path"].values
labels = train_df["encoded_label"].values.astype(np.int32)

dataset = tf.data.Dataset.from_tensor_slices(
    (image_paths, labels)
)

# =====================================
# 4. IMAGE PREPROCESSING
# =====================================

def load_image(image_path, label):

    image = tf.io.read_file(image_path)

    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMAGE_SIZE)

    image = tf.cast(image, tf.float32) / 255.0

    return image, label


dataset = dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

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
# 6. APPLY AUGMENTATION
# =====================================

def augment_image(image, label):

    image = augmentation(image, training=True)

    return image, label


augmented_ds = (
    dataset
    .shuffle(1000, seed=42)
    .batch(BATCH_SIZE)
    .map(
        lambda images, labels: (
            augmentation(images, training=True),
            labels
        ),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    .prefetch(tf.data.AUTOTUNE)
)

# =====================================
# 7. DISPLAY AUGMENTED IMAGES
# =====================================

images, labels = next(iter(augmented_ds))

plt.figure(figsize=(12, 8))

for i in range(9):

    plt.subplot(3, 3, i + 1)

    plt.imshow(
        tf.clip_by_value(images[i], 0, 1).numpy()
    )

    class_index = int(labels[i].numpy())

    plt.title(class_names[class_index], fontsize=8)

    plt.axis("off")

plt.suptitle("PlantVillage Augmented Images")

plt.tight_layout()

plt.savefig("graphs/augmented_images.png")

plt.show()

# =====================================
# 8. FINAL REPORT
# =====================================

print("\n========== AUGMENTATION SUMMARY ==========")

print("Total classes:", len(class_names))
print("Training images:", len(train_df))
print("Image size:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)

print("\nAugmentation techniques:")
print("1. Random Horizontal Flip")
print("2. Random Rotation")
print("3. Random Zoom")
print("4. Random Contrast")

print("\nData augmentation completed successfully!")
