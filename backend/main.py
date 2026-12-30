
import os

# --------------------------------
# TENSORFLOW CONFIGURATION
# --------------------------------

# Force CPU execution on Render
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"

import sqlite3
import uuid
import threading

from datetime import datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import tensorflow as tf

from PIL import Image, UnidentifiedImageError

from fastapi import (
    FastAPI,
    File,
    HTTPException,
    UploadFile
)

from fastapi.middleware.cors import CORSMiddleware


# --------------------------------
# TENSORFLOW CPU THREAD LIMITS
# --------------------------------

try:
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:
    pass


# --------------------------------
# PROJECT PATHS
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_plant_disease.keras"

BACKEND_DIR = BASE_DIR / "backend"

UPLOAD_DIR = BACKEND_DIR / "uploads"

DATABASE_PATH = BACKEND_DIR / "predictions.db"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------
# CLASS NAMES
# --------------------------------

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


# --------------------------------
# MODEL CONFIGURATION
# --------------------------------

model = None

model_lock = threading.Lock()

MAX_UPLOAD_SIZE = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png"
}


# --------------------------------
# LOAD CNN MODEL
# --------------------------------

def get_cnn_model():

    global model

    if model is not None:
        return model

    with model_lock:

        if model is not None:
            return model

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"CNN model not found: {MODEL_PATH}"
            )

        print("Loading plant disease CNN model...")

        model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        print("CNN model loaded successfully.")

        return model


# --------------------------------
# FASTAPI APPLICATION
# --------------------------------

app = FastAPI(
    title="Plant Disease Detection API",
    description="CNN-based plant disease prediction, history and analytics",
    version="1.0"
)


# --------------------------------
# CORS CONFIGURATION
# --------------------------------

default_cors_origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8501",
    "http://127.0.0.1:8501",
]

configured_cors_origins = os.environ.get("CORS_ORIGINS")

cors_origins = (
    [
        origin.strip().rstrip("/")
        for origin in configured_cors_origins.split(",")
        if origin.strip()
    ]
    if configured_cors_origins
    else default_cors_origins
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# --------------------------------
# DATABASE CONNECTION
# --------------------------------

def get_connection():

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30
    )

    connection.row_factory = sqlite3.Row

    return connection


# --------------------------------
# DATABASE SETUP
# --------------------------------

def create_database():

    connection = get_connection()

    try:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                filename TEXT NOT NULL,

                image_path TEXT NOT NULL,

                predicted_class TEXT NOT NULL,

                confidence REAL NOT NULL,

                created_at TEXT NOT NULL

            )
        """)

        connection.commit()

    finally:

        connection.close()


create_database()


# --------------------------------
# IMAGE PREPROCESSING
# --------------------------------

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(
        (224, 224)
    )

    image_array = np.array(
        image,
        dtype=np.float32
    ) / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# --------------------------------
# HOME API
# --------------------------------

@app.get("/")
def home():

    return {
        "message": "Plant Disease Detection API is running",

        "model_loaded": model is not None,

        "available_endpoints": [
            "/",
            "/predict",
            "/history",
            "/analytics",
            "/docs"
        ]
    }


# --------------------------------
# MODEL STATUS API
# --------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# --------------------------------
# PREDICTION API
# --------------------------------

@app.post("/predict")
async def predict_disease(
    file: UploadFile = File(...)
):

    # Check file extension

    extension = Path(
        file.filename or ""
    ).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:

        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are allowed"
        )

    # Read uploaded image

    image_bytes = await file.read(
        MAX_UPLOAD_SIZE + 1
    )

    if not image_bytes:

        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty"
        )

    if len(image_bytes) > MAX_UPLOAD_SIZE:

        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 10 MB"
        )

    # Validate and preprocess image

    try:

        with Image.open(
            BytesIO(image_bytes)
        ) as uploaded_image:

            uploaded_image.load()

            image = uploaded_image.convert("RGB")

        processed_image = preprocess_image(
            image
        )

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid image file"
        )

    # Load cached CNN model

    try:

        current_model = get_cnn_model()

    except Exception as e:

        print(
            f"Model loading error: {e}"
        )

        raise HTTPException(
            status_code=503,
            detail="CNN model could not be loaded. Check model file and available memory."
        ) from e

    # Generate prediction

    try:

        predictions = current_model.predict(
            processed_image,
            verbose=0
        )

        probabilities = np.asarray(
            predictions[0],
            dtype=np.float32
        )

        if probabilities.size != len(CLASS_NAMES):

            raise ValueError(
                "Model output does not match the eight disease classes"
            )

        # Convert logits to probabilities if necessary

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

        predicted_index = int(
            np.argmax(probabilities)
        )

        disease_name = CLASS_NAMES[
            predicted_index
        ]

        confidence = float(
            probabilities[predicted_index] * 100
        )

    except Exception as e:

        print(
            f"Prediction error: {e}"
        )

        raise HTTPException(
            status_code=500,
            detail="Error occurred during disease prediction"
        ) from e

    # --------------------------------
    # SAVE UPLOADED IMAGE
    # --------------------------------

    image_id = uuid.uuid4().hex

    saved_filename = (
        image_id + extension
    )

    image_path = (
        UPLOAD_DIR / saved_filename
    )

    try:

        image.save(
            image_path,
            format="JPEG" if extension in {".jpg", ".jpeg"} else "PNG"
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail="Could not save uploaded image"
        ) from e

    # --------------------------------
    # SAVE PREDICTION TO DATABASE
    # --------------------------------

    created_at = datetime.now(
        ).astimezone().isoformat()

    relative_image_path = str(
        image_path.relative_to(BASE_DIR)
    )

    try:

        connection = get_connection()

        cursor = connection.execute(
            """
            INSERT INTO predictions
            (
                filename,
                image_path,
                predicted_class,
                confidence,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                file.filename or saved_filename,
                relative_image_path,
                disease_name,
                confidence,
                created_at
            )
        )

        prediction_id = cursor.lastrowid

        connection.commit()

    except Exception as e:

        if image_path.exists():
            image_path.unlink()

        raise HTTPException(
            status_code=500,
            detail="Could not save prediction to database"
        ) from e

    finally:

        if "connection" in locals():
            connection.close()

    # --------------------------------
    # RETURN PREDICTION RESULT
    # --------------------------------

    return {

        "message": "Prediction successful",

        "prediction_id": prediction_id,

        "filename": file.filename,

        "predicted_class": disease_name,

        "confidence": round(
            confidence,
            2
        ),

        "probabilities": {

            CLASS_NAMES[i]: round(
                float(probabilities[i]) * 100,
                2
            )

            for i in range(
                len(CLASS_NAMES)
            )

        },

        "created_at": created_at

    }


# --------------------------------
# PREDICTION HISTORY API
# --------------------------------

@app.get("/history")
def get_prediction_history():

    connection = get_connection()

    try:

        rows = connection.execute(
            """
            SELECT *
            FROM predictions
            ORDER BY id DESC
            """
        ).fetchall()

        return {

            "total_records": len(rows),

            "history": [
                dict(row)
                for row in rows
            ]

        }

    finally:

        connection.close()


# --------------------------------
# ANALYTICS API
# --------------------------------

@app.get("/analytics")
def get_analytics():

    connection = get_connection()

    try:

        total = connection.execute(
            """
            SELECT COUNT(*)
            FROM predictions
            """
        ).fetchone()[0]

        disease_counts = connection.execute(
            """
            SELECT
                predicted_class,
                COUNT(*) AS count
            FROM predictions
            GROUP BY predicted_class
            ORDER BY count DESC
            """
        ).fetchall()

        average_confidence = connection.execute(
            """
            SELECT AVG(confidence)
            FROM predictions
            """
        ).fetchone()[0]

        return {

            "total_predictions": total,

            "average_confidence": round(
                average_confidence or 0,
                2
            ),

            "disease_distribution": [
                dict(row)
                for row in disease_counts
            ]

        }

    finally:

        connection.close()
