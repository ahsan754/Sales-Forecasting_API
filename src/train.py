import pandas as pd
import numpy as np
from prophet import Prophet
import xgboost as xgb
import statsmodels.api as sm
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import os
import joblib
import warnings

# Ignore statistical and TensorFlow warnings to keep the terminal clean
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

os.makedirs("models", exist_ok=True)

def train_prophet(train_df: pd.DataFrame, state_name: str):
    print(f"  -> Training Prophet for {state_name}...")
    df_prophet = train_df[['date', 'sales']].rename(columns={'date': 'ds', 'sales': 'y'})
    model = Prophet(yearly_seasonality=True, weekly_seasonality=True)
    model.fit(df_prophet)
    joblib.dump(model, f"models/{state_name}_prophet.pkl")
    return model

def train_xgboost(train_df: pd.DataFrame, state_name: str):
    print(f"  -> Training XGBoost for {state_name}...")
    df_clean = train_df.dropna()
    X = df_clean.drop(columns=['date', 'state', 'sales'])
    X = X.select_dtypes(include=['int32', 'int64', 'float32', 'float64'])
    y = df_clean['sales']
    model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, objective='reg:squarederror')
    model.fit(X, y)
    joblib.dump(model, f"models/{state_name}_xgboost.pkl")
    return model

def train_arima(train_df: pd.DataFrame, state_name: str):
    print(f"  -> Training ARIMA for {state_name}...")
    df_ts = train_df.set_index('date')['sales']
    model = sm.tsa.statespace.SARIMAX(
        df_ts, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False, enforce_invertibility=False
    )
    fitted_model = model.fit(disp=False)
    joblib.dump(fitted_model, f"models/{state_name}_arima.pkl")
    return fitted_model

# --- NEW HELPER FUNCTION FOR LSTM ---
def create_sequences(data, seq_length):
    """Chops data into time-series sequences (windows) for the LSTM."""
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:(i + seq_length)])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)

# --- NEW LSTM FUNCTION ---
def train_lstm(train_df: pd.DataFrame, state_name: str):
    print(f"  -> Training LSTM for {state_name}...")
    
    # 1. Prepare and scale the data
    data = train_df[['sales']].values
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    # 2. Create sequences (Look back 30 days to predict next day)
    seq_length = 30
    X, y = create_sequences(scaled_data, seq_length)
    
    # 3. Reshape for LSTM [samples, time steps, features]
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    
    # 4. Build the Neural Network
    model = Sequential()
    model.add(LSTM(50, activation='relu', input_shape=(seq_length, 1)))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    
    # 5. Train (Keeping epochs low so it doesn't take hours on a CPU)
    model.fit(X, y, epochs=10, batch_size=32, verbose=0)
    
    # 6. Save BOTH the model and the scaler (we need the scaler to reverse predictions later)
    model.save(f"models/{state_name}_lstm.keras")
    joblib.dump(scaler, f"models/{state_name}_lstm_scaler.pkl")
    
    return model

def train_all_models(train_df: pd.DataFrame):
    states = train_df['state'].unique()
    
    for state in states[:2]: # Still testing on 2 states
        print(f"\n--- Processing State: {state} ---")
        state_data = train_df[train_df['state'] == state]
        
        train_prophet(state_data, state)
        train_xgboost(state_data, state)
        train_arima(state_data, state)
        train_lstm(state_data, state) # <-- Added LSTM
        
        print(f"  [OK] All 4 Models saved for {state}")

if __name__ == "__main__":
    from preprocess import load_and_clean_data
    from features import create_features, get_train_val_split
    
    df = load_and_clean_data(r"C:\Users\MD. AHSAN\OneDrive\Documents\Desktop\Sales-Forecasting-API\data\Forecasting Case- Study.xlsx") 
    df = create_features(df)
    train_df, val_df = get_train_val_split(df, val_weeks=8)
    
    train_all_models(train_df)