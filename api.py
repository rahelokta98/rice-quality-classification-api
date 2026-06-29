"""
============================================================
FASTAPI SERVER
Rice Quality Classification
============================================================
"""

import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI
from fastapi import File
from fastapi import HTTPException
from fastapi import UploadFile

from config import (
    MODEL_NAME,
    MODEL_VERSION,
    UPLOAD_DIR
)

from load_model import get_model
from predict import predict_image

# ============================================================
# CREATE DIRECTORY
# ============================================================

UPLOAD_DIR.mkdir(
    exist_ok=True
)

# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(

    title="Rice Quality Classification API",

    version=MODEL_VERSION

)

# ============================================================
# STARTUP
# ============================================================

@app.on_event("startup")
def startup():

    get_model()

# ============================================================
# ROOT
# ============================================================

@app.get("/")
def home():

    return {

        "success": True,

        "message": "Rice Quality Classification API",

        "version": MODEL_VERSION

    }

# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():

    return {

        "success": True,

        "status": "healthy",

        "model_loaded": True,

        "model": MODEL_NAME,

        "version": MODEL_VERSION

    }

# ============================================================
# PREDICT
# ============================================================

@app.post("/predict")
async def predict(

    image: UploadFile = File(...)

):

    suffix = Path(

        image.filename

    ).suffix

    filename = (

        f"{uuid.uuid4()}{suffix}"

    )

    file_path = (

        UPLOAD_DIR / filename

    )

    try:

        with open(

            file_path,

            "wb"

        ) as buffer:

            shutil.copyfileobj(

                image.file,

                buffer

            )

        return predict_image(

            file_path

        )

    except Exception as e:

        raise HTTPException(

            status_code=500,

            detail={

                "success": False,

                "error": {

                    "code": "PREDICTION_ERROR",

                    "message": str(e)

                }

            }

        )

    finally:

        if file_path.exists():

            file_path.unlink()