
import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Configuration
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

TEST_CSV = "dataset/processed/test.csv"
MAPPING_CSV = "dataset/processed/class_mapping.csv"
MODEL_PATH = "models/best_plant_disease.keras"

os.makedirs("graphs", exist_ok=True)

print("\n========== MODEL EVALUATION ==========")

# 2. Load test data and class mapping
test_df = pd.read_csv(TEST_CSV)
mapping_df = pd.read_csv(MAPPING_CSV)

class_names = (
    mapping_df.sort_values("class_index")["class_name"].tolist()
)

print("Testing images:", len(test_df))
print("Number of classes:", len(class_names))
print("Classes:", class_names)

# 3. Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

print("\nModel loaded successfully!")

# 4. Preprocess test images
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

test_ds = tf.data.Dataset.from_tensor_slices(
    (
        test_df["image_path"].values,
        test_df["encoded_label"].values.astype(np.int32)
    )
)

test_ds = test_ds.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_ds = test_ds.batch(BATCH_SIZE).prefetch(
    tf.data.AUTOTUNE
)

# 5. Make predictions
y_true = np.concatenate([
    labels.numpy() for _, labels in test_ds
])

predictions = model.predict(test_ds)
y_pred = np.argmax(predictions, axis=1)

# 6. Calculate test accuracy
accuracy = accuracy_score(y_true, y_pred)

print("\n========== TEST ACCURACY ==========")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# 7. Classification report
report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
)

print("\n========== CLASSIFICATION REPORT ==========")
print(report)

with open("graphs/classification_report.txt", "w") as file:
    file.write(report)

# 8. Confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names)))
)

plt.figure(figsize=(12, 9))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Plant Disease Detection - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig("graphs/confusion_matrix.png")
plt.show()

# 9. Save evaluation results
with open("graphs/evaluation_results.txt", "w") as file:
    file.write(f"Test Accuracy: {accuracy * 100:.2f}%\n\n")
    file.write(report)

print("\n========== EVALUATION COMPLETED ==========")
print("Accuracy saved.")
print("Classification report saved.")
print("Confusion matrix saved.")