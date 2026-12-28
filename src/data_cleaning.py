
from pathlib import Path
from PIL import Image
import pandas as pd

# =====================================
# 1. CONFIGURATION
# =====================================

DATASET_PATH = Path("dataset/archive (1)/PlantVillage")
GRAPH_PATH = Path("graphs")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

print("\n========== DATA CLEANING ==========")

# =====================================
# 2. SCAN IMAGES
# =====================================

valid_images = []
corrupted_images = []
image_records = []

for image_path in DATASET_PATH.rglob("*"):

    if not image_path.is_file():
        continue

    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        continue

    try:
        with Image.open(image_path) as img:
            img.verify()

        with Image.open(image_path) as img:
            width, height = img.size
            image_format = img.format

        valid_images.append(image_path)

        image_records.append({
            "image_path": str(image_path),
            "class_name": image_path.parent.name,
            "width": width,
            "height": height,
            "format": image_format
        })

    except Exception:
        corrupted_images.append(image_path)

# =====================================
# 3. CLEANING SUMMARY
# =====================================

print("\nTotal valid images:", len(valid_images))
print("Total corrupted images:", len(corrupted_images))

# =====================================
# 4. SAVE CLEAN IMAGE REPORT
# =====================================

df = pd.DataFrame(image_records)

GRAPH_PATH.mkdir(parents=True, exist_ok=True)

df.to_csv(
    GRAPH_PATH / "clean_image_report.csv",
    index=False
)

# =====================================
# 5. SAVE CORRUPTED IMAGE REPORT
# =====================================

corrupted_df = pd.DataFrame({
    "corrupted_image": [str(p) for p in corrupted_images]
})

corrupted_df.to_csv(
    GRAPH_PATH / "corrupted_images.csv",
    index=False
)

print("\nCleaning completed successfully!")
print("Reports saved inside graphs folder.")
