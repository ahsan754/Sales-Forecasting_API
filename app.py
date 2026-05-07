from fastapi import FastAPI, HTTPException
import pandas as pd
import joblib
import os
from datetime import timedelta

# Initialize the API
app = FastAPI(
    title="Sales Forecasting API",
    description="An end-to-end time series forecasting system.",
    version="1.0.0"
)

@app.get("/")
def home():
    return {"message": "Welcome to the Sales Forecasting API! Go to /docs to test the endpoints."}

@app.get("/predict/{state}")
def predict_sales(state: str, weeks: int = 8):
    """
    Forecasts future sales for a given state.
    Default forecast horizon is 8 weeks.
    """
    model_path = f"models/{state}_prophet.pkl"
    
    # 1. Check if the model exists
    if not os.path.exists(model_path):
        raise HTTPException(
            status_code=404, 
            detail=f"Model for '{state}' not found. Did you run the training script for this state?"
        )
    
    # 2. Load the trained model
    try:
        model = joblib.load(model_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading model: {str(e)}")
    
    # 3. Create future dates (8 weeks = 56 days)
    # We create a dataframe with the exact column name 'ds' that Prophet expects
    future_days = weeks * 7
    future_dates = model.make_future_dataframe(periods=future_days, freq='D')
    
    # 4. Make Predictions
    forecast = model.predict(future_dates)
    
    # 5. Extract just the future 56 days (tail of the dataframe)
    future_forecast = forecast[['ds', 'yhat']].tail(future_days)
    
    # Format the output into a clean JSON list
    predictions = [
        {"date": row['ds'].strftime('%Y-%m-%d'), "predicted_sales": round(row['yhat'], 2)}
        for _, row in future_forecast.iterrows()
    ]
    
    return {
        "state": state,
        "forecast_horizon_weeks": weeks,
        "total_days_predicted": future_days,
        "predictions": predictions
    }