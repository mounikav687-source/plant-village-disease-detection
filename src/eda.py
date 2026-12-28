
import os
from pathlib import Path
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image, ImageFile

# Allow Pillow to inspect partially downloaded images
ImageFile.LOAD_TRUNCATED_IMAGES = False

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATASET_PATH = Path("dataset/archive (1)/PlantVillage")
GRAPH_PATH = Path("graphs")

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

GRAPH_PATH.mkdir(parents=True, exist_ok=True)

sns.set_style("whitegrid")


# ==========================================
# 2. CHECK DATASET
# ==========================================

print("\n========== PLANTVILLAGE EDA ==========")

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_PATH}"
    )

print("Dataset loaded successfully!")
print("Dataset path:", DATASET_PATH.resolve())


# ==========================================
# 3. FIND IMAGE FILES AND CLASS FOLDERS
# ==========================================

image_files = [
    file for file in DATASET_PATH.rglob("*")
    if file.is_file()
    and file.suffix.lower() in IMAGE_EXTENSIONS
]

if not image_files:
    raise ValueError("No images found in the dataset!")

# Class folders are directories containing images directly
class_folders = sorted({
    file.parent for file in image_files
})

print("\n========== DATASET INFORMATION ==========")

print("Total Classes:", len(class_folders))
print("Total Images:", len(image_files))


# ==========================================
# 4. CLASS-WISE IMAGE COUNT
# ==========================================

class_counts = {}

print("\n========== CLASS IMAGE COUNTS ==========")

for folder in class_folders:

    class_name = str(
        folder.relative_to(DATASET_PATH)
    )

    count = sum(
        1 for file in image_files
        if file.parent == folder
    )

    class_counts[class_name] = count

    print(f"{class_name}: {count}")

df = pd.DataFrame(
    list(class_counts.items()),
    columns=["Class", "Image_Count"]
)

df = df.sort_values(
    by="Class"
).reset_index(drop=True)

print("\nTotal Classes:", len(df))
print("Total Images:", df["Image_Count"].sum())


# ==========================================
# 5. CLASS DISTRIBUTION GRAPH
# ==========================================

plt.figure(figsize=(14, 7))

sns.barplot(
    data=df,
    x="Class",
    y="Image_Count"
)

plt.title("PlantVillage Class Distribution")
plt.xlabel("Plant Disease Classes")
plt.ylabel("Number of Images")
plt.xticks(rotation=90)

plt.tight_layout()

plt.savefig(
    GRAPH_PATH / "class_distribution.png"
)

plt.show()


# ==========================================
# 6. IMAGE DIMENSIONS AND FORMATS
# ==========================================

dimensions = []
formats = Counter()

valid_images = 0
corrupted_images = []

print("\n========== IMAGE VALIDATION ==========")

for image_path in image_files:

    try:
        with Image.open(image_path) as img:

            img.verify()

        # Reopen image after verify
        with Image.open(image_path) as img:

            dimensions.append(img.size)
            formats[img.format] += 1

        valid_images += 1

    except Exception as error:

        corrupted_images.append(str(image_path))

print("Valid Images:", valid_images)
print("Corrupted Images:", len(corrupted_images))

print("\n========== IMAGE DIMENSIONS ==========")

dimension_counts = Counter(dimensions)

for dimension, count in dimension_counts.most_common():
    print(dimension, ":", count)

print("\n========== IMAGE FORMATS ==========")

for image_format, count in formats.items():
    print(image_format, ":", count)


# ==========================================
# 7. IMAGE DIMENSION GRAPH
# ==========================================

dimension_df = pd.DataFrame(
    dimension_counts.items(),
    columns=["Dimension", "Count"]
)

if not dimension_df.empty:

    dimension_df["Dimension"] = (
        dimension_df["Dimension"].astype(str)
    )

    plt.figure(figsize=(10, 5))

    sns.barplot(
        data=dimension_df,
        x="Dimension",
        y="Count"
    )

    plt.title("Image Dimensions Distribution")
    plt.xlabel("Image Dimensions")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        GRAPH_PATH / "image_dimensions.png"
    )

    plt.show()


# ==========================================
# 8. HEALTHY VS DISEASED IMAGES
# ==========================================

healthy_images = 0
diseased_images = 0

for class_name, count in class_counts.items():

    if "healthy" in class_name.lower():
        healthy_images += count
    else:
        diseased_images += count

print("\n========== HEALTHY VS DISEASED ==========")

print("Healthy Images:", healthy_images)
print("Diseased Images:", diseased_images)

health_df = pd.DataFrame({
    "Category": ["Healthy", "Diseased"],
    "Count": [healthy_images, diseased_images]
})

plt.figure(figsize=(7, 5))

sns.barplot(
    data=health_df,
    x="Category",
    y="Count"
)

plt.title("Healthy vs Diseased Images")
plt.xlabel("Category")
plt.ylabel("Number of Images")

plt.tight_layout()

plt.savefig(
    GRAPH_PATH / "healthy_vs_diseased.png"
)

plt.show()


# ==========================================
# 9. DISPLAY SAMPLE IMAGES
# ==========================================

sample_classes = class_folders[:8]

if sample_classes:

    fig, axes = plt.subplots(
        2, 4,
        figsize=(15, 8)
    )

    axes = axes.flatten()

    for index, folder in enumerate(sample_classes):

        samples = [
            file for file in image_files
            if file.parent == folder
        ]

        if not samples:
            continue

        image_path = samples[0]

        with Image.open(image_path) as img:
            axes[index].imshow(img.convert("RGB"))

        axes[index].set_title(
            str(folder.relative_to(DATASET_PATH))
        )

        axes[index].axis("off")

    for index in range(len(sample_classes), len(axes)):
        axes[index].axis("off")

    plt.suptitle("Sample Images from PlantVillage Dataset")

    plt.tight_layout()

    plt.savefig(
        GRAPH_PATH / "sample_images.png"
    )

    plt.show()


# ==========================================
# 10. CHECK DUPLICATE IMAGE FILES
# ==========================================

import hashlib

hash_counts = Counter()
image_hashes = {}

for image_path in image_files:

    try:
        with open(image_path, "rb") as file:
            file_hash = hashlib.md5(
                file.read()
            ).hexdigest()

        hash_counts[file_hash] += 1

        image_hashes[str(image_path)] = file_hash

    except Exception as error:
        print("Hash error:", image_path, error)

duplicate_groups = sum(
    1 for count in hash_counts.values()
    if count > 1
)

duplicate_extra_images = sum(
    count - 1
    for count in hash_counts.values()
    if count > 1
)

print("\n========== DUPLICATE IMAGE CHECK ==========")

print("Duplicate Groups:", duplicate_groups)
print("Extra Duplicate Images:", duplicate_extra_images)


# ==========================================
# 11. SAVE CSV REPORTS
# ==========================================

df.to_csv(
    GRAPH_PATH / "class_image_counts.csv",
    index=False
)

dimension_df.to_csv(
    GRAPH_PATH / "image_dimensions.csv",
    index=False
)

corrupted_df = pd.DataFrame(
    corrupted_images,
    columns=["Corrupted_Image_Path"]
)

corrupted_df.to_csv(
    GRAPH_PATH / "corrupted_images.csv",
    index=False
)

duplicate_df = pd.DataFrame(
    [
        {
            "Image_Path": path,
            "Image_Hash": file_hash
        }
        for path, file_hash in image_hashes.items()
        if hash_counts[file_hash] > 1
    ]
)

duplicate_df.to_csv(
    GRAPH_PATH / "duplicate_images.csv",
    index=False
)


# ==========================================
# 12. FINAL EDA REPORT
# ==========================================

print("\n========== FINAL EDA REPORT ==========")

print("Total Classes:", len(class_folders))
print("Total Images:", len(image_files))
print("Valid Images:", valid_images)
print("Corrupted Images:", len(corrupted_images))
print("Duplicate Groups:", duplicate_groups)
print("Healthy Images:", healthy_images)
print("Diseased Images:", diseased_images)

print("\nEDA completed successfully!")

print("Reports and graphs saved in:", GRAPH_PATH)
