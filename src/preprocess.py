import pandas as pd

def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """Loads the Excel file, cleans column names, and handles missing values."""
    print(f"Loading data from {filepath}...")
    df = pd.read_excel(filepath)
    
    # 1. Clean column names (make them lowercase)
    # This turns 'State', 'Date', 'Total', 'Category' into 'state', 'date', 'total', 'category'
    df.columns = [col.lower().strip().replace(' ', '_') for col in df.columns]
    
    # 2. Rename 'total' to 'sales' so it matches our feature engineering logic
    if 'total' in df.columns:
        df = df.rename(columns={'total': 'sales'})
        
    # 3. Ensure date is a proper datetime object
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        
    # 4. Sort chronologically by state and date to prevent data leakage
    df = df.sort_values(by=['state', 'date']).reset_index(drop=True)
    
    # 5. Handle Missing Values: Interpolate missing sales, then forward/backward fill the rest
    print("Handling missing values...")
    df['sales'] = df.groupby('state')['sales'].transform(
        lambda x: x.interpolate(method='linear').ffill().bfill()
    )
    
    return df