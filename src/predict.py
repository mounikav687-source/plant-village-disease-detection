
import argparse
import numpy as np
import tensorflow as tf

from pathlib import Path
from PIL import Image


# =====================================
# PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_plant_disease.keras"


# =====================================
# CLASS NAMES
# Keep the same order as model training
# =====================================

CLASS_NAMES = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy"
]


# =====================================
# LOAD TRAINED MODEL
# =====================================

def load_trained_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    print("CNN model loaded successfully!")

    return model


# =====================================
# IMAGE PREPROCESSING
# =====================================

def preprocess_image(image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = Image.open(image_path).convert("RGB")

    image = image.resize((224, 224))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    # Keep pixel scaling consistent with training.
    # This assumes training used RGB values in 0-255.

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# =====================================
# PREDICT PLANT DISEASE
# =====================================

def predict_disease(image_path, model):

    processed_image = preprocess_image(image_path)

    predictions = model.predict(
        processed_image,
        verbose=0
    )

    probabilities = predictions[0]

    # Apply softmax only if model outputs logits
    if (
        np.any(probabilities < 0)
        or not np.isclose(
            np.sum(probabilities),
            1.0,
            atol=0.01
        )
    ):
        probabilities = tf.nn.softmax(
            probabilities
        ).numpy()

    if len(probabilities) != len(CLASS_NAMES):
        raise ValueError(
            "Model output classes do not match CLASS_NAMES."
        )

    predicted_index = int(
        np.argmax(probabilities)
    )

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(
        probabilities[predicted_index] * 100
    )

    return predicted_class, confidence, probabilities


# =====================================
# DISPLAY PREDICTION RESULTS
# =====================================

def display_results(
    predicted_class,
    confidence,
    probabilities
):

    print("\n================================")
    print("     PLANT DISEASE PREDICTION")
    print("================================")

    print("\nPredicted Disease:")
    print(predicted_class.replace("_", " "))

    print(f"\nConfidence: {confidence:.2f}%")

    if "healthy" in predicted_class.lower():
        print("\nResult: Plant is classified as HEALTHY.")
    else:
        print("\nResult: Plant is classified as DISEASED.")

    print("\nAll Class Probabilities:")

    for class_name, probability in zip(
        CLASS_NAMES,
        probabilities
    ):
        print(
            f"{class_name.replace('_', ' ')}: "
            f"{probability * 100:.2f}%"
        )

    print("\n================================")


# =====================================
# MAIN FUNCTION
# =====================================

def main():

    parser = argparse.ArgumentParser(
        description="Plant Disease Detection using CNN"
    )

    parser.add_argument(
        "image",
        help="Path to the plant leaf image"
    )

    args = parser.parse_args()

    try:

        model = load_trained_model()

        predicted_class, confidence, probabilities = (
            predict_disease(args.image, model)
        )

        display_results(
            predicted_class,
            confidence,
            probabilities
        )

    except Exception as error:

        print("\nPrediction Error:")
        print(error)


# =====================================
# RUN PROGRAM
# =====================================

if __name__ == "__main__":
    main()
