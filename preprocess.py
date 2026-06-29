"""
============================================================
PREPROCESS IMAGE
============================================================
"""

import cv2
import numpy as np

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from config import IMAGE_SIZE

# ============================================================
# LOAD IMAGE
# ============================================================

def load_image(image_path):
    """
    Membaca gambar dari path kemudian mengubah
    format BGR menjadi RGB.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Gambar tidak ditemukan: {image_path}"
        )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    return image


# ============================================================
# PREPROCESS E1
# ============================================================

def preprocess_image(image):
    """
    Preprocessing identik dengan notebook E1.
    """

    image = image.astype(np.float32)

    image = cv2.resize(
        image,
        IMAGE_SIZE
    )

    image = preprocess_input(image)

    return image


# ============================================================
# PREPARE INPUT MODEL
# ============================================================

def prepare_input(image_path):
    """
    Menghasilkan tensor dengan shape:
    (1,224,224,3)
    """

    image = load_image(image_path)

    image = preprocess_image(image)

    image = np.expand_dims(
        image,
        axis=0
    )

    return image