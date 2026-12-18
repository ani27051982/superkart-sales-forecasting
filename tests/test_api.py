"""Tests for the SuperKart FastAPI service (api.py) using the real model bundle."""

import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api
from tests.stubs import NaNModel, NegativeModel

client = TestClient(api.app)


def test_root_describes_the_service():
    body = client.get("/").json()

    assert body == {
        "application": "SuperKart Sales Forecasting API",
        "status": "running",
        "model_name": "Random Forest",
        "documentation": "/docs",
        "health_check": "/health",
        "prediction_endpoint": "/predict",
        "batch_prediction_endpoint": "/predict-batch",
    }


def test_health_reports_loaded_artifacts():
    assert client.get("/health").json() == {
        "status": "healthy",
        "model_loaded": True,
        "preprocessor_loaded": True,
        "model_name": "Random Forest",
    }


def test_model_info_lists_required_features(input_schema):
    body = client.get("/model-info").json()

    assert body["prediction_target"] == "Product_Store_Sales_Total"
    assert body["required_features"] == input_schema["feature_order"]
    assert body["required_feature_count"] == 12


def test_single_prediction_matches_the_model(sample_features):
    response = client.post("/predict", json={"features": sample_features})

    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == "Random Forest"
    assert body["prediction_target"] == "Product_Store_Sales_Total"
    expected = api.MODEL.predict(
        api.PREPROCESSOR.transform(
            pd.DataFrame([sample_features])[api.RAW_FEATURE_ORDER]
        )
    )[0]
    assert body["predicted_sales"] == pytest.approx(expected)
    assert body["predicted_sales"] > 0


def test_single_prediction_ignores_extra_fields_and_column_order(sample_features):
    shuffled = dict(reversed(list(sample_features.items())))
    shuffled["Unused_Column"] = "ignored"

    with_extra = client.post("/predict", json={"features": shuffled}).json()
    plain = client.post("/predict", json={"features": sample_features}).json()

    assert with_extra["predicted_sales"] == pytest.approx(plain["predicted_sales"])


def test_single_prediction_reports_missing_features(sample_features):
    features = dict(sample_features)
    del features["Product_MRP"]
    del features["Store_Type"]

    response = client.post("/predict", json={"features": features})

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Missing required model features: ['Product_MRP', 'Store_Type']"
    )


def test_single_prediction_requires_a_features_object():
    assert client.post("/predict", json={}).status_code == 422


def test_unexpected_failures_return_500(sample_features, monkeypatch):
    class BrokenPreprocessor:
        def transform(self, frame):
            raise RuntimeError("preprocessor crashed")

    monkeypatch.setattr(api, "PREPROCESSOR", BrokenPreprocessor())

    single = client.post("/predict", json={"features": sample_features})
    batch = client.post("/predict-batch", json={"records": [sample_features]})

    assert single.status_code == 500
    assert single.json()["detail"] == (
        "Prediction could not be completed: preprocessor crashed"
    )
    assert batch.status_code == 500
    assert batch.json()["detail"] == (
        "Batch prediction could not be completed: preprocessor crashed"
    )


def test_non_finite_predictions_are_rejected(sample_features, monkeypatch):
    monkeypatch.setattr(api, "MODEL", NaNModel())

    response = client.post("/predict", json={"features": sample_features})

    assert response.status_code == 422
    assert response.json()["detail"] == "The model generated invalid predictions."


def test_negative_predictions_are_clipped_to_zero(sample_features, monkeypatch):
    monkeypatch.setattr(api, "MODEL", NegativeModel())

    single = client.post("/predict", json={"features": sample_features}).json()
    batch = client.post(
        "/predict-batch", json={"records": [sample_features, sample_features]}
    ).json()

    assert single["predicted_sales"] == 0.0
    assert batch["predictions"] == [0.0, 0.0]
    assert batch["total_predicted_sales"] == 0.0


def test_batch_prediction_summarises_results(sample_features):
    cheaper = dict(sample_features, Product_MRP=60.0, Product_Weight=8.0)
    records = [sample_features, cheaper, sample_features]

    response = client.post("/predict-batch", json={"records": records})

    assert response.status_code == 200
    body = response.json()
    assert body["prediction_count"] == 3
    preds = body["predictions"]
    assert preds[0] == pytest.approx(preds[2])
    assert preds[0] != pytest.approx(preds[1])
    assert body["total_predicted_sales"] == pytest.approx(sum(preds))
    assert body["average_predicted_sales"] == pytest.approx(np.mean(preds))


def test_batch_prediction_validation(sample_features):
    empty_list = client.post("/predict-batch", json={"records": []})
    empty_record = client.post("/predict-batch", json={"records": [{}]})
    partial = client.post(
        "/predict-batch", json={"records": [{"Product_Weight": 10.0}]}
    )

    assert empty_list.status_code == 422
    assert empty_record.status_code == 422
    assert empty_record.json()["detail"] == "Prediction input cannot be empty."
    assert partial.status_code == 422
    assert partial.json()["detail"].startswith("Missing required model features:")


def test_generate_predictions_directly(sample_features):
    frame = pd.DataFrame([sample_features, sample_features])

    result = api.generate_predictions(frame)

    assert isinstance(result, np.ndarray)
    assert result.shape == (2,)
    with pytest.raises(ValueError, match="cannot be empty"):
        api.generate_predictions(pd.DataFrame())


def test_missing_model_bundle_stops_start_up(monkeypatch):
    real_exists = Path.exists
    monkeypatch.setattr(
        Path,
        "exists",
        lambda self: False if self.name == "superkart_inference_bundle.joblib"
        else real_exists(self),
    )

    with pytest.raises(FileNotFoundError, match="Inference bundle not found"):
        runpy.run_path(api.__file__, run_name="api_without_bundle")


def test_defaults_when_bundle_has_no_names(monkeypatch):
    bundle = {
        "preprocessor": api.PREPROCESSOR,
        "model": api.MODEL,
        "raw_feature_order": api.RAW_FEATURE_ORDER,
    }
    monkeypatch.setattr("joblib.load", lambda path: bundle)

    namespace = runpy.run_path(api.__file__, run_name="api_unnamed")

    assert namespace["MODEL_NAME"] == "SuperKart Forecasting Model"
    assert namespace["TARGET_COLUMN"] == "Product_Store_Sales_Total"


def test_running_as_script_starts_uvicorn(monkeypatch):
    calls = []
    monkeypatch.setattr("uvicorn.run", lambda *a, **kw: calls.append((a, kw)))

    runpy.run_path(api.__file__, run_name="__main__")

    assert calls == [
        (("api:app",), {"host": "0.0.0.0", "port": 8000, "reload": False})
    ]
