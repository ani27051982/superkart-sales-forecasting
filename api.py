from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# =============================================================================
# Application Configuration
# =============================================================================

APP_DIRECTORY = Path(__file__).resolve().parent

MODEL_FILE = (
    APP_DIRECTORY
    / "superkart_inference_bundle.joblib"
)


# =============================================================================
# Load Model Bundle
# =============================================================================

if not MODEL_FILE.exists():
    raise FileNotFoundError(
        f"Inference bundle not found: {MODEL_FILE}"
    )

INFERENCE_BUNDLE = joblib.load(
    MODEL_FILE
)

PREPROCESSOR = INFERENCE_BUNDLE[
    "preprocessor"
]

MODEL = INFERENCE_BUNDLE[
    "model"
]

RAW_FEATURE_ORDER = INFERENCE_BUNDLE[
    "raw_feature_order"
]

MODEL_NAME = INFERENCE_BUNDLE.get(
    "model_name",
    "SuperKart Forecasting Model"
)

TARGET_COLUMN = INFERENCE_BUNDLE.get(
    "target_column",
    "Product_Store_Sales_Total"
)


# =============================================================================
# FastAPI Application
# =============================================================================

app = FastAPI(
    title="SuperKart Sales Forecasting API",
    description=(
        "REST API for predicting product-store sales using the trained "
        "SuperKart machine learning model."
    ),
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# =============================================================================
# Request Models
# =============================================================================

class SinglePredictionRequest(BaseModel):
    """
    A single product-store record.

    Feature names must match the required model input columns.
    """

    features: Dict[str, Any] = Field(
        ...,
        description=(
            "Dictionary containing one value for every required model feature."
        )
    )


class BatchPredictionRequest(BaseModel):
    """
    Multiple product-store records.
    """

    records: List[Dict[str, Any]] = Field(
        ...,
        min_length=1,
        description=(
            "List of product-store records to be predicted."
        )
    )


# =============================================================================
# Response Models
# =============================================================================

class SinglePredictionResponse(BaseModel):

    model_name: str

    prediction_target: str

    predicted_sales: float


class BatchPredictionResponse(BaseModel):

    model_name: str

    prediction_target: str

    prediction_count: int

    predictions: List[float]

    average_predicted_sales: float

    total_predicted_sales: float


# =============================================================================
# Prediction Utilities
# =============================================================================

def validate_feature_columns(
    input_frame: pd.DataFrame
) -> None:
    """Validate that all required model features are present."""

    missing_features = [
        feature_name
        for feature_name in RAW_FEATURE_ORDER
        if feature_name not in input_frame.columns
    ]

    if missing_features:
        raise ValueError(
            "Missing required model features: "
            f"{missing_features}"
        )


def generate_predictions(
    input_frame: pd.DataFrame
) -> np.ndarray:
    """Preprocess raw input and generate non-negative predictions."""

    if input_frame.empty:
        raise ValueError(
            "Prediction input cannot be empty."
        )

    validate_feature_columns(
        input_frame
    )

    ordered_input = input_frame[
        RAW_FEATURE_ORDER
    ].copy()

    processed_input = PREPROCESSOR.transform(
        ordered_input
    )

    predictions = MODEL.predict(
        processed_input
    )

    predictions = np.asarray(
        predictions,
        dtype=float
    )

    if not np.isfinite(
        predictions
    ).all():
        raise ValueError(
            "The model generated invalid predictions."
        )

    return np.maximum(
        predictions,
        0
    )


# =============================================================================
# Root Endpoint
# =============================================================================

@app.get(
    "/",
    tags=["Application"]
)
def root() -> Dict[str, Any]:

    return {
        "application": "SuperKart Sales Forecasting API",
        "status": "running",
        "model_name": MODEL_NAME,
        "documentation": "/docs",
        "health_check": "/health",
        "prediction_endpoint": "/predict",
        "batch_prediction_endpoint": "/predict-batch"
    }


# =============================================================================
# Health Endpoint
# =============================================================================

@app.get(
    "/health",
    tags=["Application"]
)
def health_check() -> Dict[str, Any]:

    return {
        "status": "healthy",
        "model_loaded": MODEL is not None,
        "preprocessor_loaded": PREPROCESSOR is not None,
        "model_name": MODEL_NAME
    }


# =============================================================================
# Model Information Endpoint
# =============================================================================

@app.get(
    "/model-info",
    tags=["Model"]
)
def model_information() -> Dict[str, Any]:

    return {
        "model_name": MODEL_NAME,
        "prediction_target": TARGET_COLUMN,
        "required_feature_count": len(
            RAW_FEATURE_ORDER
        ),
        "required_features": RAW_FEATURE_ORDER
    }


# =============================================================================
# Single Prediction Endpoint
# =============================================================================

@app.post(
    "/predict",
    response_model=SinglePredictionResponse,
    tags=["Prediction"]
)
def predict_single_record(
    request: SinglePredictionRequest
) -> SinglePredictionResponse:

    try:

        input_frame = pd.DataFrame(
            [
                request.features
            ]
        )

        prediction = generate_predictions(
            input_frame
        )[0]

        return SinglePredictionResponse(
            model_name=MODEL_NAME,
            prediction_target=TARGET_COLUMN,
            predicted_sales=float(
                prediction
            )
        )

    except ValueError as validation_error:

        raise HTTPException(
            status_code=422,
            detail=str(
                validation_error
            )
        ) from validation_error

    except Exception as prediction_error:

        raise HTTPException(
            status_code=500,
            detail=(
                "Prediction could not be completed: "
                f"{prediction_error}"
            )
        ) from prediction_error


# =============================================================================
# Batch Prediction Endpoint
# =============================================================================

@app.post(
    "/predict-batch",
    response_model=BatchPredictionResponse,
    tags=["Prediction"]
)
def predict_multiple_records(
    request: BatchPredictionRequest
) -> BatchPredictionResponse:

    try:

        input_frame = pd.DataFrame(
            request.records
        )

        predictions = generate_predictions(
            input_frame
        )

        prediction_list = [
            float(
                prediction
            )
            for prediction in predictions
        ]

        return BatchPredictionResponse(
            model_name=MODEL_NAME,
            prediction_target=TARGET_COLUMN,
            prediction_count=len(
                prediction_list
            ),
            predictions=prediction_list,
            average_predicted_sales=float(
                predictions.mean()
            ),
            total_predicted_sales=float(
                predictions.sum()
            )
        )

    except ValueError as validation_error:

        raise HTTPException(
            status_code=422,
            detail=str(
                validation_error
            )
        ) from validation_error

    except Exception as prediction_error:

        raise HTTPException(
            status_code=500,
            detail=(
                "Batch prediction could not be completed: "
                f"{prediction_error}"
            )
        ) from prediction_error


# =============================================================================
# Local Execution
# =============================================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=False
    )
