"""Tests for the SuperKart Streamlit app (app.py) using Streamlit's AppTest."""

import io
import json
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.stubs import NaNModel

APP_FILE = str(Path(__file__).resolve().parents[1] / "app.py")
TIMEOUT = 60


@pytest.fixture(autouse=True)
def clear_streamlit_caches():
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def run_app() -> AppTest:
    at = AppTest.from_file(APP_FILE, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, at.exception
    return at


def csv_upload(frame: pd.DataFrame, monkeypatch) -> None:
    """Make st.file_uploader return the frame as an uploaded CSV."""
    data = frame.to_csv(index=False).encode("utf-8")
    monkeypatch.setattr(
        st, "file_uploader", lambda *a, **kw: io.BytesIO(data)
    )


def test_page_layout_and_model_information(input_schema):
    at = run_app()

    assert at.title[0].value == "🛒 SuperKart Sales Forecasting"
    sidebar = [m.value for m in at.sidebar.markdown]
    assert "**Model:** Random Forest" in sidebar
    assert "**Target:** Product_Store_Sales_Total" in sidebar
    assert "**Required Features:** 12" in sidebar
    assert at.sidebar.info[0].value.startswith("Predictions are estimates")
    assert [t.label for t in at.tabs] == [
        "Single Prediction",
        "Batch Prediction",
        "Model Details",
    ]

    numeric = {n.label: n.value for n in at.number_input}
    assert numeric.keys() == input_schema["numerical_features"].keys()
    for name, config in input_schema["numerical_features"].items():
        assert numeric[name] == pytest.approx(config["default"])
    selects = {s.label: s.value for s in at.selectbox}
    for name, config in input_schema["categorical_features"].items():
        assert selects[name] == config.get("default", config["options"][0])

    assert at.code[0].value == "\n".join(input_schema["feature_order"])
    feature_table = next(d.value for d in at.dataframe if "Feature" in d.value.columns)
    assert list(feature_table["Feature"]) == input_schema["feature_order"]
    assert list(feature_table["Position"]) == list(range(1, 13))
    assert at.caption[-1].value.startswith("SuperKart Sales Forecasting")


def test_single_prediction(sample_features):
    at = run_app()
    for name, value in sample_features.items():
        widgets = [w for w in at.number_input if w.label == name] or [
            w for w in at.selectbox if w.label == name
        ]
        if widgets:
            widgets[0].set_value(value)
    at.button[0].click().run()

    assert not at.exception
    assert at.success[0].value == "Prediction generated successfully."
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Model Used"] == "Random Forest"
    predicted = float(metrics["Predicted Product-Store Sales"].replace(",", ""))
    assert predicted > 0
    submitted = next(d.value for d in at.dataframe if "Product_MRP" in d.value.columns)
    assert submitted.iloc[0]["Product_MRP"] == pytest.approx(
        sample_features["Product_MRP"]
    )


def test_single_prediction_error_is_shown(monkeypatch):
    import joblib

    real_load = joblib.load

    def load_with_broken_model(path):
        bundle = dict(real_load(path))
        bundle["model"] = NaNModel()
        return bundle

    monkeypatch.setattr(joblib, "load", load_with_broken_model)
    at = run_app()
    at.button[0].click().run()

    assert at.error[0].value == (
        "Prediction failed: The model generated invalid predictions."
    )
    assert not at.success


def test_batch_prediction(sample_features, monkeypatch):
    rows = pd.DataFrame([sample_features] * 3)
    rows.loc[1, "Product_MRP"] = 60.0
    csv_upload(rows, monkeypatch)
    at = run_app()

    preview = next(d.value for d in at.dataframe if "Product_MRP" in d.value.columns)
    assert len(preview) == 3
    assert list(preview["Product_MRP"]) == pytest.approx([rows.loc[0, "Product_MRP"], 60.0, rows.loc[2, "Product_MRP"]])
    generate = next(b for b in at.button if b.label == "Generate Batch Predictions")
    generate.click().run()

    assert not at.exception
    assert at.success[0].value == "Generated 3 predictions."
    metrics = {m.label: m.value for m in at.metric}
    assert set(metrics) == {
        "Average Prediction",
        "Maximum Prediction",
        "Total Predicted Sales",
    }
    output = next(
        d.value
        for d in at.dataframe
        if "Predicted_Product_Store_Sales_Total" in d.value.columns
    )
    predictions = output["Predicted_Product_Store_Sales_Total"]
    assert len(predictions) == 3
    assert (predictions >= 0).all()
    total = float(metrics["Total Predicted Sales"].replace(",", ""))
    assert total == pytest.approx(predictions.sum(), abs=0.01)


def test_batch_prediction_with_missing_columns(sample_features, monkeypatch):
    partial = pd.DataFrame([sample_features]).drop(columns=["Store_Size"])
    csv_upload(partial, monkeypatch)
    at = run_app()

    next(b for b in at.button if b.label == "Generate Batch Predictions").click().run()

    assert at.error[0].value == (
        "Batch prediction failed: The input data is missing required columns: "
        "['Store_Size']"
    )


def test_unreadable_upload_is_reported(monkeypatch):
    monkeypatch.setattr(st, "file_uploader", lambda *a, **kw: io.BytesIO(b""))
    at = run_app()

    assert at.error[0].value.startswith("Batch prediction failed:")


def test_schema_variants(monkeypatch, input_schema):
    schema = json.loads(json.dumps(input_schema))
    schema["numerical_features"] = {}
    names = list(schema["categorical_features"])
    first, second, third = (schema["categorical_features"][n] for n in names[:3])
    first["default"] = "not an option"
    second.pop("default", None)
    third.pop("options", None)
    third.pop("default", None)
    monkeypatch.setattr(json, "load", lambda handle: schema)

    at = run_app()

    assert len(at.number_input) == 0
    selects = {s.label: s for s in at.selectbox}
    assert selects[names[0]].value == first["options"][0]
    assert selects[names[1]].value == second["options"][0]
    assert selects[names[2]].options == ["Unknown"]
    assert selects[names[2]].value == "Unknown"
    headings = [m.value for m in at.markdown]
    assert "#### Numerical Features" not in headings
    assert "#### Categorical Features" in headings


def test_empty_schema_shows_only_the_submit_button(monkeypatch):
    monkeypatch.setattr(json, "load", lambda handle: {})

    at = run_app()

    assert len(at.number_input) == 0 and len(at.selectbox) == 0
    assert at.button[0].label == "Predict Sales"


@pytest.mark.parametrize(
    "missing", ["superkart_inference_bundle.joblib", "input_schema.json"]
)
def test_missing_artifacts_stop_the_app(missing, monkeypatch):
    real_exists = Path.exists
    monkeypatch.setattr(
        Path, "exists", lambda self: False if self.name == missing else real_exists(self)
    )

    at = AppTest.from_file(APP_FILE, default_timeout=TIMEOUT)
    at.run()

    assert at.error[0].value.startswith("Application artifacts could not be loaded:")
    assert missing in at.error[0].value
    assert len(at.tabs) == 0


def test_bundle_without_names_uses_defaults(monkeypatch):
    import joblib

    real_load = joblib.load

    def load_unnamed(path):
        bundle = dict(real_load(path))
        bundle.pop("model_name")
        bundle.pop("target_column")
        return bundle

    monkeypatch.setattr(joblib, "load", load_unnamed)
    at = run_app()

    sidebar = [m.value for m in at.sidebar.markdown]
    assert "**Model:** SuperKart Forecasting Model" in sidebar
    assert "**Target:** Product_Store_Sales_Total" in sidebar
