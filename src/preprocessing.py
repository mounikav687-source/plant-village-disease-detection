
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

# =====================================
# 1. CONFIGURATION
# ===================================== 
DATASET_PATH = Path("dataset/archive (1)/PlantVillage/PlantVillage")

OUTPUT_PATH = Path("dataset/processed")

IMAGE_SIZE = (224, 224)
TEST_SIZE = 0.15
VAL_SIZE = 0.15
RANDOM_STATE = 42

print("\n========== IMAGE PREPROCESSING ==========")

# =====================================
# 2. LOAD IMAGE PATHS AND LABELS
# =====================================

image_paths = []
labels = []

for image_path in DATASET_PATH.rglob("*"):

    if image_path.is_file() and image_path.suffix.lower() in {
        ".jpg", ".jpeg", ".png"
    }:

        image_paths.append(str(image_path))
        labels.append(image_path.parent.name)

df = pd.DataFrame({
    "image_path": image_paths,
    "label": labels
})

print("Total images:", len(df))
print("Total classes:", df["label"].nunique())

# =====================================
# 3. ENCODE LABELS
# =====================================

class_names = sorted(df["label"].unique())

class_to_index = {
    name: index
    for index, name in enumerate(class_names)
}

df["encoded_label"] = df["label"].map(class_to_index)

print("\nClass mapping:")
print(class_to_index)

# =====================================
# 4. SPLIT DATASET
# =====================================

train_df, temp_df = train_test_split(
    df,
    test_size=TEST_SIZE + VAL_SIZE,
    random_state=RANDOM_STATE,
    stratify=df["encoded_label"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=TEST_SIZE / (TEST_SIZE + VAL_SIZE),
    random_state=RANDOM_STATE,
    stratify=temp_df["encoded_label"]
)

print("\nTraining images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))

# =====================================
# 5. IMAGE PREPROCESSING FUNCTION
# =====================================

def preprocess_image(image_path):

    with Image.open(image_path) as img:

        img = img.convert("RGB")
        img = img.resize(IMAGE_SIZE)

        image_array = np.array(img, dtype=np.float32)

        # Normalize pixels from 0-255 to 0-1
        image_array = image_array / 255.0

    return image_array

# =====================================
# 6. SAVE DATASET SPLIT INFORMATION
# =====================================

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

train_df.to_csv(
    OUTPUT_PATH / "train.csv", index=False
)

val_df.to_csv(
    OUTPUT_PATH / "validation.csv", index=False
)

test_df.to_csv(
    OUTPUT_PATH / "test.csv", index=False
)

# Save class mapping
pd.DataFrame({
    "class_name": class_names,
    "class_index": range(len(class_names))
}).to_csv(
    OUTPUT_PATH / "class_mapping.csv",
    index=False
)

# =====================================
# 7. TEST SAMPLE PREPROCESSING
# =====================================

sample_image = preprocess_image(df.iloc[0]["image_path"])

print("\nSample image shape:", sample_image.shape)
print("Minimum pixel value:", sample_image.min())
print("Maximum pixel value:", sample_image.max())

# =====================================
# 8. FINAL REPORT
# =====================================

print("\n========== PREPROCESSING SUMMARY ==========")

print("Image size:", IMAGE_SIZE)
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

print("\nPreprocessing completed successfully!")
