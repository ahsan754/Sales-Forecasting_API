import pandas as pd
import numpy as np

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generates lag features, rolling statistics, and temporal features."""
    print("Creating time-series features...")
    df = df.copy()
    
    # 1. Temporal Features
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    # 2. Lag Features (t-1, t-7, t-30)
    # We must group by state so we don't accidentally pull a lag from a different state!
    df['lag_1'] = df.groupby('state')['sales'].shift(1)
    df['lag_7'] = df.groupby('state')['sales'].shift(7)
    df['lag_30'] = df.groupby('state')['sales'].shift(30)
    
    # 3. Rolling Mean & Standard Deviation (7-day window)
    df['rolling_mean_7'] = df.groupby('state')['sales'].transform(
        lambda x: x.rolling(window=7, min_periods=1).mean()
    )
    df['rolling_std_7'] = df.groupby('state')['sales'].transform(
        lambda x: x.rolling(window=7, min_periods=1).std().fillna(0)
    )
    
    # Drop rows with NaN values created by the 30-day shift 
    # (XGBoost and LSTM need clean rows to train properly)
    df = df.dropna().reset_index(drop=True)
    
    return df

def get_train_val_split(df: pd.DataFrame, val_weeks: int = 8):
    """Splits data chronologically to prevent data leakage."""
    # The assignment asks to forecast the next 8 weeks. 
    # So we use the *last* 8 weeks of our known data as the validation set.
    val_days = val_weeks * 7
    
    # Find the cutoff date
    max_date = df['date'].max()
    cutoff_date = max_date - pd.Timedelta(days=val_days)
    
    train_df = df[df['date'] <= cutoff_date]
    val_df = df[df['date'] > cutoff_date]
    
    return train_df, val_df