"""
============================================================
LOAD MODEL
============================================================
"""

import os
import sys

# ============================================================
# HIDE TENSORFLOW INFO LOG
# ============================================================

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf

from config import MODEL_PATH

# ============================================================
# MODEL CACHE
# ============================================================

_model = None

# ============================================================
# LOAD MODEL
# ============================================================

def get_model() -> tf.keras.Model:
    """
    Memuat model hanya satu kali.
    Model akan disimpan di memori dan digunakan kembali.
    """

    global _model

    if _model is None:

        print(
            "Loading model...",
            file=sys.stderr
        )

        try:

            _model = tf.keras.models.load_model(
                MODEL_PATH
            )

            print(
                "Model berhasil dimuat.",
                file=sys.stderr
            )

        except Exception as e:

            raise RuntimeError(
                f"Gagal memuat model:\n{MODEL_PATH}\n\n{e}"
            )

    return _model