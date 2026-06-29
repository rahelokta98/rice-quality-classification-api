"""
============================================================
PREDICT IMAGE
============================================================
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from config import (
    ALLOWED_EXTENSIONS,
    CLASSES,
    ROUND_DECIMAL,
    MODEL_NAME,
    MODEL_VERSION
)

from load_model import get_model
from preprocess import prepare_input


# ============================================================
# PREDICT IMAGE
# ============================================================

def predict_image(image_path: str) -> dict:

    image_path = Path(image_path)

    # ========================================================
    # VALIDASI FILE
    # ========================================================

    if not image_path.exists():

        raise FileNotFoundError(
            f"File tidak ditemukan : {image_path}"
        )

    if image_path.suffix.lower() not in ALLOWED_EXTENSIONS:

        raise ValueError(
            f"Format file tidak didukung : {image_path.suffix}"
        )

    # ========================================================
    # LOAD IMAGE
    # ========================================================

    image = prepare_input(
        image_path
    )

    # ========================================================
    # LOAD MODEL
    # ========================================================

    model = get_model()

    # ========================================================
    # INFERENCE TIME
    # ========================================================

    start_time = time.perf_counter()

    prediction = model.predict(
        image,
        verbose=0
    )[0]

    processing_time = (
        time.perf_counter() - start_time
    ) * 1000

    # ========================================================
    # RESULT
    # ========================================================

    predicted_index = int(
        np.argmax(prediction)
    )

    predicted_label = CLASSES[
        predicted_index
    ]

    confidence = round(
        float(
            prediction[predicted_index] * 100
        ),
        ROUND_DECIMAL
    )

    probabilities = {

        label: round(

            float(
                prediction[i] * 100
            ),

            ROUND_DECIMAL

        )

        for i, label in enumerate(CLASSES)

    }

    return {

    "success": True,

    "model": MODEL_NAME,

    "version": MODEL_VERSION,

    "filename": image_path.name,

    "class_index": predicted_index,

    "prediction": predicted_label,

    "confidence": confidence,

    "processing_time_ms": round(
        processing_time,
        2
    ),

    "probabilities": probabilities

}
