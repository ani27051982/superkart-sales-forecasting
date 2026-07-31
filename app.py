from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# =============================================================================
# Application Configuration
# =============================================================================

st.set_page_config(
    page_title="SuperKart Sales Forecasting",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

APP_DIRECTORY = Path(__file__).resolve().parent

MODEL_FILE = (
    APP_DIRECTORY
    / "superkart_inference_bundle.joblib"
)

SCHEMA_FILE = (
    APP_DIRECTORY
    / "input_schema.json"
)


# =============================================================================
# Load Application Artifacts
# =============================================================================

@st.cache_resource
def load_inference_bundle():
    """Load the fitted preprocessor and trained forecasting model."""

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {MODEL_FILE}"
        )

    return joblib.load(
        MODEL_FILE
    )


@st.cache_data
def load_input_schema():
    """Load feature definitions used to create the prediction form."""

    if not SCHEMA_FILE.exists():
        raise FileNotFoundError(
            f"Input schema not found: {SCHEMA_FILE}"
        )

    with open(
        SCHEMA_FILE,
        "r",
        encoding="utf-8"
    ) as schema_file:

        return json.load(
            schema_file
        )


try:

    INFERENCE_BUNDLE = load_inference_bundle()

    INPUT_SCHEMA = load_input_schema()

except Exception as loading_error:

    st.error(
        f"Application artifacts could not be loaded: {loading_error}"
    )

    st.stop()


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
# Prediction Functions
# =============================================================================

def validate_input_columns(
    input_frame: pd.DataFrame
) -> None:
    """Ensure that all required model features are available."""

    missing_columns = [
        feature_name
        for feature_name in RAW_FEATURE_ORDER
        if feature_name not in input_frame.columns
    ]

    if missing_columns:

        raise ValueError(
            "The input data is missing required columns: "
            f"{missing_columns}"
        )


def predict_sales(
    input_frame: pd.DataFrame
) -> np.ndarray:
    """Transform raw input and generate non-negative sales predictions."""

    validate_input_columns(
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
# Application Header
# =============================================================================

st.title(
    "🛒 SuperKart Sales Forecasting"
)

st.markdown(
    """
    Estimate product-store sales using a trained machine learning model.

    Use **Single Prediction** for one product-store record or upload a CSV file
    under **Batch Prediction** to forecast multiple records.
    """
)

st.sidebar.header(
    "Model Information"
)

st.sidebar.write(
    f"**Model:** {MODEL_NAME}"
)

st.sidebar.write(
    f"**Target:** {TARGET_COLUMN}"
)

st.sidebar.write(
    f"**Required Features:** {len(RAW_FEATURE_ORDER)}"
)

st.sidebar.info(
    "Predictions are estimates and should be combined with current operational "
    "and market information."
)


# =============================================================================
# Prediction Tabs
# =============================================================================

single_prediction_tab, batch_prediction_tab, model_details_tab = st.tabs(
    [
        "Single Prediction",
        "Batch Prediction",
        "Model Details"
    ]
)


# =============================================================================
# Single Prediction
# =============================================================================

with single_prediction_tab:

    st.subheader(
        "Enter Product and Store Information"
    )

    user_input = {}

    with st.form(
        "single_prediction_form"
    ):

        numerical_features = INPUT_SCHEMA.get(
            "numerical_features",
            {}
        )

        categorical_features = INPUT_SCHEMA.get(
            "categorical_features",
            {}
        )

        if numerical_features:

            st.markdown(
                "#### Numerical Features"
            )

            numerical_columns = st.columns(
                2
            )

            for feature_index, (
                feature_name,
                feature_config
            ) in enumerate(
                numerical_features.items()
            ):

                with numerical_columns[
                    feature_index % 2
                ]:

                    user_input[
                        feature_name
                    ] = st.number_input(
                        label=feature_name,
                        min_value=float(
                            feature_config[
                                "minimum"
                            ]
                        ),
                        max_value=float(
                            feature_config[
                                "maximum"
                            ]
                        ),
                        value=float(
                            feature_config[
                                "default"
                            ]
                        )
                    )

        if categorical_features:

            st.markdown(
                "#### Categorical Features"
            )

            categorical_columns = st.columns(
                2
            )

            for feature_index, (
                feature_name,
                feature_config
            ) in enumerate(
                categorical_features.items()
            ):

                options = feature_config.get(
                    "options",
                    ["Unknown"]
                )

                default_value = feature_config.get(
                    "default",
                    options[0]
                )

                default_index = (
                    options.index(default_value)
                    if default_value in options
                    else 0
                )

                with categorical_columns[
                    feature_index % 2
                ]:

                    user_input[
                        feature_name
                    ] = st.selectbox(
                        label=feature_name,
                        options=options,
                        index=default_index
                    )

        prediction_button = st.form_submit_button(
            "Predict Sales",
            use_container_width=True
        )

    if prediction_button:

        try:

            input_dataframe = pd.DataFrame(
                [
                    user_input
                ]
            )

            predicted_sales = predict_sales(
                input_dataframe
            )[0]

            st.success(
                "Prediction generated successfully."
            )

            metric_column, model_column = st.columns(
                2
            )

            with metric_column:

                st.metric(
                    label="Predicted Product-Store Sales",
                    value=f"{predicted_sales:,.2f}"
                )

            with model_column:

                st.metric(
                    label="Model Used",
                    value=MODEL_NAME
                )

            with st.expander(
                "View Submitted Input"
            ):

                st.dataframe(
                    input_dataframe,
                    use_container_width=True
                )

        except Exception as prediction_error:

            st.error(
                f"Prediction failed: {prediction_error}"
            )


# =============================================================================
# Batch Prediction
# =============================================================================

with batch_prediction_tab:

    st.subheader(
        "Upload Batch Prediction Data"
    )

    st.write(
        "Upload a CSV file containing all required model features."
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=[
            "csv"
        ]
    )

    with st.expander(
        "Required CSV Columns"
    ):

        st.code(
            "\n".join(
                RAW_FEATURE_ORDER
            )
        )

    if uploaded_file is not None:

        try:

            batch_input = pd.read_csv(
                uploaded_file
            )

            st.write(
                "Uploaded Data Preview"
            )

            st.dataframe(
                batch_input.head(),
                use_container_width=True
            )

            if st.button(
                "Generate Batch Predictions",
                use_container_width=True
            ):

                batch_predictions = predict_sales(
                    batch_input
                )

                batch_output = batch_input.copy()

                batch_output[
                    "Predicted_Product_Store_Sales_Total"
                ] = batch_predictions

                st.success(
                    f"Generated {len(batch_output):,} predictions."
                )

                summary_column_1, summary_column_2, summary_column_3 = st.columns(
                    3
                )

                summary_column_1.metric(
                    "Average Prediction",
                    f"{batch_predictions.mean():,.2f}"
                )

                summary_column_2.metric(
                    "Maximum Prediction",
                    f"{batch_predictions.max():,.2f}"
                )

                summary_column_3.metric(
                    "Total Predicted Sales",
                    f"{batch_predictions.sum():,.2f}"
                )

                st.dataframe(
                    batch_output,
                    use_container_width=True
                )

                output_csv = batch_output.to_csv(
                    index=False
                ).encode(
                    "utf-8"
                )

                st.download_button(
                    label="Download Prediction Results",
                    data=output_csv,
                    file_name="Predicted_Sales.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        except Exception as batch_error:

            st.error(
                f"Batch prediction failed: {batch_error}"
            )


# =============================================================================
# Model Details
# =============================================================================

with model_details_tab:

    st.subheader(
        "Deployment Details"
    )

    st.write(
        f"**Selected Model:** {MODEL_NAME}"
    )

    st.write(
        f"**Prediction Target:** {TARGET_COLUMN}"
    )

    st.write(
        f"**Number of Input Features:** {len(RAW_FEATURE_ORDER)}"
    )

    st.markdown(
        "#### Required Feature Order"
    )

    feature_table = pd.DataFrame(
        {
            "Position": range(
                1,
                len(RAW_FEATURE_ORDER) + 1
            ),
            "Feature": RAW_FEATURE_ORDER
        }
    )

    st.dataframe(
        feature_table,
        use_container_width=True,
        hide_index=True
    )

    st.markdown(
        """
        #### Prediction Workflow

        1. User inputs product and store information.
        2. The saved preprocessing pipeline transforms the raw values.
        3. The trained regression model generates the sales forecast.
        4. Negative outputs, if any, are converted to zero.
        5. The prediction is displayed or downloaded as a CSV file.
        """
    )


# =============================================================================
# Footer
# =============================================================================

st.divider()

st.caption(
    "SuperKart Sales Forecasting | Academic Machine Learning Project"
)
