---
title: superkart-sales-forecasting
emoji: 🛒
sdk: docker
app_port: 7860
pinned: false
---

# 🛒 superkart-sales-forecasting

[![Validate SuperKart Project](https://github.com/ani27051982/superkart-sales-forecasting/actions/workflows/validate.yml/badge.svg?branch=main)](https://github.com/ani27051982/superkart-sales-forecasting/actions/workflows/validate.yml)
[![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/ani27051982/superkart-sales-forecasting/badges/coverage.json)](https://github.com/ani27051982/superkart-sales-forecasting/actions/workflows/validate.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-337AB7)
![LightGBM](https://img.shields.io/badge/LightGBM-Boosting-9ACD32)
![CatBoost](https://img.shields.io/badge/CatBoost-Boosting-FFCC00)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20UI-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerised-2496ED?logo=docker&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Spaces-FFD21E?logo=huggingface&logoColor=black)
![Project](https://img.shields.io/badge/Project-Sales%20Forecasting-blue)

An end-to-end machine learning project for predicting SuperKart
product-store sales.

## Objective

Predict `Product_Store_Sales_Total` to support inventory planning,
replenishment, procurement, and store-level decision-making.

## Workflow

Data validation → EDA → Feature engineering → Preprocessing →
Model training → Tuning → Evaluation → Deployment

## Final Model Performance

| Metric | Result |
|---|---:|
| Model | Random Forest |
| MAE | 108.8061 |
| RMSE | 295.3720 |
| R² | 0.9236 |
| Generalization | Good |

## Important Features

- `Product_MRP`
- `Store_Location_City_Type`
- `Store_Type`
- `Store_Size`
- `Product_Weight`

## Application Features

- Single-record prediction
- Batch CSV prediction
- Downloadable prediction results
- Streamlit frontend
- FastAPI backend
- Docker deployment
- Hugging Face online inference

## Run Locally

Install dependencies:

    pip install -r requirements.txt

Run Streamlit:

    streamlit run app.py --server.port 7860

Run FastAPI:

    uvicorn api:app --host 0.0.0.0 --port 8000

Run the tests (FastAPI TestClient and Streamlit AppTest, with coverage):

    pip install -r requirements-dev.txt
    python -m pytest --cov=api --cov=app

## API Endpoints

- `GET /health`
- `GET /model-info`
- `POST /predict`
- `POST /predict-batch`
- `GET /docs`

## Business Recommendations

- Maintain higher stock for combinations with high predicted sales.
- Use batch forecasts before replenishment and procurement.
- Review low-visibility and underperforming products.
- Retrain the model periodically using recent sales data.

## Deployment

## Deployment URLs

### GitHub Repository

[https://github.com/ani27051982/superkart-sales-forecasting](https://github.com/ani27051982/superkart-sales-forecasting)

### Hugging Face Space

[https://huggingface.co/spaces/animesh27051982/superkart-sales-forecasting](https://huggingface.co/spaces/animesh27051982/superkart-sales-forecasting)

### Public Streamlit Application

[https://animesh27051982-superkart-sales-forecasting.hf.space](https://animesh27051982-superkart-sales-forecasting.hf.space)

The deployed Streamlit application supports single-record prediction, batch
CSV prediction, and downloadable prediction results.

## Author

Animesh Kumar Dubey
