# 📈 End-to-End Sales Forecasting API

## 📝 Project Overview
This project is a production-ready, end-to-end time series forecasting system designed to predict the next 8 weeks (56 days) of sales for various US states. It acts as a complete Machine Learning backend, handling data ingestion, automated feature engineering, multi-model training, model selection, and API deployment.

## 🏗️ Architecture
The system is built modularly to reflect real-world software engineering standards:
* `data/`: Contains the raw historical sales data.
* `src/`: Contains the core machine learning pipeline (`preprocess.py`, `features.py`, `train.py`).
* `models/`: Stores the serialized, trained model artifacts (`.pkl`, `.keras`).
* `app.py`: The FastAPI backend that serves the predictions.

## 🧠 Machine Learning Pipeline
To ensure the highest accuracy, the pipeline trains and evaluates four distinct model architectures for each state:
1. **ARIMA (SARIMAX):** A classical statistical model configured to handle weekly seasonality.
2. **Facebook Prophet:** An additive model excellent at capturing daily, weekly, and yearly seasonal patterns.
3. **XGBoost:** A tree-based ensemble method. We engineered custom time-series features for this model, including:
   * **Lag Features:** t-1, t-7, t-30 days to capture past dependencies.
   * **Rolling Statistics:** 7-day moving averages and standard deviations.
   * **Temporal Flags:** Day of week, month, and weekend flags.
4. **LSTM (Deep Learning):** A Long Short-Term Memory neural network designed to capture complex, non-linear sequence dependencies.

*Note: Strict chronological splitting was used for the Train/Validation sets to prevent future data leakage.*

## 🚀 How to Run the API Locally

**1. Clone the repository and navigate to the directory:**
```bash
git clone [https://github.com/ahsan754/Sales-Forecasting_API.git](https://github.com/ahsan754/Sales-Forecasting_API.git)
cd Sales-Forecasting_API
