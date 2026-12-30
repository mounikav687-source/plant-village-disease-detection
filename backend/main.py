
import os
import sqlite3
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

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
# FASTAPI APPLICATION
# --------------------------------

app = FastAPI(
    title="Plant Disease Detection API",
    description="CNN-based plant disease prediction, history and analytics",
    version="1.0"
)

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

model = None

# --------------------------------
# DATABASE SETUP
# --------------------------------

def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection

def create_database():
    connection = get_connection()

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
    connection.close()

create_database()

# --------------------------------
# LOAD CNN MODEL
# --------------------------------

def get_cnn_model():
    global model

    if model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(f"Model not found: {MODEL_PATH}")

        model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

    return model

# --------------------------------
# IMAGE PREPROCESSING
# --------------------------------

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((224, 224))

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
# PREDICTION API
# --------------------------------

@app.post("/predict")
async def predict_disease(file: UploadFile = File(...)):

    try:
    current_model = get_cnn_model()
except Exception:
    raise HTTPException(
        status_code=503,
        detail="CNN model could not be loaded"
    )

    allowed_extensions = {".jpg", ".jpeg", ".png"}

    extension = Path(file.filename or "").suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are allowed"
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty"
        )

    try:
        image = Image.open(BytesIO(image_bytes))
        image.load()
        processed_image = preprocess_image(image)

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file"
        )

   predictions = current_model.predict(
    processed_image,
    verbose=0
)

    probabilities = predictions[0]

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

    predicted_index = int(np.argmax(probabilities))

    disease_name = CLASS_NAMES[predicted_index]

    confidence = float(
        probabilities[predicted_index] * 100
    )

    # Save uploaded image
    image_id = uuid.uuid4().hex
    saved_filename = image_id + extension
    image_path = UPLOAD_DIR / saved_filename

    image.save(image_path)

    created_at = datetime.now().astimezone().isoformat()

    # Save prediction in database
    connection = get_connection()

    cursor = connection.execute(
        """
        INSERT INTO predictions
        (filename, image_path, predicted_class, confidence, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            file.filename or saved_filename,
            str(image_path.relative_to(BASE_DIR)),
            disease_name,
            confidence,
            created_at
        )
    )

    prediction_id = cursor.lastrowid

    connection.commit()
    connection.close()

    return {
        "message": "Prediction successful",
        "prediction_id": prediction_id,
        "filename": file.filename,
        "predicted_class": disease_name,
        "confidence": round(confidence, 2),
        "probabilities": {
            CLASS_NAMES[i]: round(float(probabilities[i]) * 100, 2)
            for i in range(len(CLASS_NAMES))
        },
        "created_at": created_at
    }

# --------------------------------
# PREDICTION HISTORY API
# --------------------------------

@app.get("/history")
def get_prediction_history():

    connection = get_connection()

    rows = connection.execute(
        """
        SELECT * FROM predictions
        ORDER BY id DESC
        """
    ).fetchall()

    connection.close()

    return {
        "total_records": len(rows),
        "history": [dict(row) for row in rows]
    }

# --------------------------------
# ANALYTICS API
# --------------------------------

@app.get("/analytics")
def get_analytics():

    connection = get_connection()

    total = connection.execute(
        "SELECT COUNT(*) FROM predictions"
    ).fetchone()[0]

    disease_counts = connection.execute(
        """
        SELECT predicted_class, COUNT(*) AS count
        FROM predictions
        GROUP BY predicted_class
        ORDER BY count DESC
        """
    ).fetchall()

    average_confidence = connection.execute(
        """
        SELECT AVG(confidence) FROM predictions
        """
    ).fetchone()[0]

    connection.close()

    return {
        "total_predictions": total,
        "average_confidence": round(average_confidence or 0, 2),
        "disease_distribution": [
            dict(row) for row in disease_counts
        ]
    }

# --------------------------------
# HOME API
# --------------------------------

@app.get("/")
def home():
    return {
        "message": "Plant Disease Detection API is running",
        "model_loaded": model is not None,
        "available_endpoints": [
            "/predict",
            "/history",
            "/analytics",
            "/docs"
        ]
    }
