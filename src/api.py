import os
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
from datetime import datetime

# --- Import your project's functions ---
from src.predict import load_model, ensure_features
from src.features import prepare_features
from src.config import PROC_DIR, MODELS_DIR

# --- Load Model & History (at startup) ---
print("🚀 Loading model and historical data...")
MODEL_PATH = os.path.join(MODELS_DIR, "ensemble_model.joblib")
DATA_PATH = os.path.join(PROC_DIR, "combined_weekly.csv")

try:
    # 1. Load the trained model and feature list
    model, feature_list = load_model()
    print("✅ Model loaded successfully.")

    # 2. Load the *full* historical data
    # This is ESSENTIAL for calculating lags and rolling features.
    history_df = pd.read_csv(DATA_PATH, parse_dates=["Date"], dayfirst=True)
    print(f"✅ Historical data loaded ({len(history_df)} rows).")

except FileNotFoundError as e:
    print(f"❌ Error: {e}")
    print("Please run data_prep.py and train.py first.")
    exit()

# --- Initialize FastAPI app ---
app = FastAPI(
    title="Sales Forecasting API",
    description="API to predict future sales using ML and real-time data.",
)

# --- Define API request and response models ---
class PredictionRequest(BaseModel):
    Store: int
    Dept: int
    Date: str  # e.g., "2025-10-31"

class LiveData(BaseModel):
    Temperature: float
    Fuel_Price: float
    CPI: float
    Unemployment: float
    IsHoliday: bool

class PredictionResponse(BaseModel):
    store: int
    dept: int
    predicted_date: str
    predicted_sales: float
    live_data_used: LiveData

# --- Helper Functions for External APIs ---
# ⚠️ REPLACE THESE SIMULATIONS WITH REAL API CALLS ⚠️

async def fetch_weather_forecast(date_str: str, location_query: str = "UK"):
    """
    Simulated function to get forecasted weather.
    Replace this with a real API call (e.g., OpenWeatherMap, Met Office).
    You will need to map 'Store' to a real location.
    """
    print(f"S-API: Fetching weather for {location_query} on {date_str}...")
    # Simulated data:
    return {
        "Temperature": 12.5  # Example: 12.5°C
    }

async def fetch_economic_data(date_str: str, country_query: str = "UK"):
    """
    Simulated function to get UK economic data from ONS.
    Note: CPI/Unemployment is released MONTHLY, not daily.
    Your code should fetch the *latest available* data.
    """
    print(f"S-API: Fetching latest economic data for {country_query}...")
    # Simulated data (latest available monthly figures):
    return {
        "CPI": 132.8,  # Example: UK CPIH
        "Unemployment": 4.3  # Example: 4.3%
    }

async def fetch_fuel_price(date_str: str, country_query: str = "UK"):
    """
    Simulated function to get UK fuel price.
    This data is often weekly.
    """
    print(f"S-API: Fetching latest fuel price for {country_query}...")
    # Simulated data (price per litre in Pence):
    return {
        "Fuel_Price": 145.5  # Example: 145.5p
    }

def get_is_holiday(date_str: str) -> bool:
    """
    Checks if a date falls within one of the 4 holiday weeks.
    This is based on the ranges you provided.
    """
    try:
        date = pd.to_datetime(date_str)
        m, d = date.month, date.day

        # Super Bowl: 8-Feb to 12-Feb
        if m == 2 and (8 <= d <= 12):
            return True
        # Labor Day: 6-Sep to 10-Sep
        if m == 9 and (6 <= d <= 10):
            return True
        # Thanksgiving: 23-Nov to 29-Nov
        if m == 11 and (23 <= d <= 29):
            return True
        # Christmas: 27-Dec to 31-Dec
        if m == 12 and (27 <= d <= 31):
            return True
            
        return False
    except Exception:
        return False

# --- Prediction Endpoint ---
@app.post("/predict", response_model=PredictionResponse)
async def predict_sales(request: PredictionRequest):
    """
    Predict sales for a future store/dept/date.
    This endpoint fetches real-time data, combines it with historical
    context, and runs the prediction.
    """

    # --- 1. Fetch Real-Time Data (Simulated) ---
    # We use asyncio.gather to run "API calls" concurrently
    weather_data = await fetch_weather_forecast(request.Date, "UK")
    econ_data = await fetch_economic_data(request.Date, "UK")
    fuel_data = await fetch_fuel_price(request.Date, "UK")
    is_holiday = get_is_holiday(request.Date)
    
    live_data = LiveData(
        Temperature=weather_data["Temperature"],
        Fuel_Price=fuel_data["Fuel_Price"],
        CPI=econ_data["CPI"],
        Unemployment=econ_data["Unemployment"],
        IsHoliday=is_holiday
    )

    # --- 2. Create the "New Data" DataFrame ---
    # This is the single row we want to predict.
    # It must contain ALL features the model was trained on.
    new_data_df = pd.DataFrame([{
        "Store": request.Store,
        "Dept": request.Dept,
        "Date": pd.to_datetime(request.Date),
        
        # --- Add Live Data ---
        "Temperature": live_data.Temperature,
        "Fuel_Price": live_data.Fuel_Price,
        "CPI": live_data.CPI,
        "Unemployment": live_data.Unemployment,
        "IsHoliday": live_data.IsHoliday,

        # --- Add Placeholders for other raw features ---
        # Assume 0 for future markdowns (or add them to the request)
        "MarkDown1": 0, "MarkDown2": 0, "MarkDown3": 0, "MarkDown4": 0, "MarkDown5": 0
    }])

    # --- 3. Run *your* Feature Engineering ---
    # This uses history_df to create lags/rolls for new_data_df.
    print("🔹 Running feature preparation...")
    feat_df = prepare_features(
        df=new_data_df,
        history_df=history_df,
        group_cols=["Store", "Dept"],
        target_col="Weekly_Sales"
    )
    
    # Handle one-hot encoding if any
    cat_cols = feat_df.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        feat_df = pd.get_dummies(feat_df, columns=cat_cols, drop_first=True)

    # --- 4. Align Features and Predict ---
    # `ensure_features` makes sure all columns (CPI, lags, etc.)
    # are present and in the correct order for the model.
    print("🔹 Aligning features and predicting...")
    X_ready = ensure_features(feat_df, feature_list)
    
    prediction = model.predict(X_ready)
    predicted_sales_value = round(prediction[0], 2)

    # --- 5. Return the Result ---
    return PredictionResponse(
        store=request.Store,
        dept=request.Dept,
        predicted_date=request.Date,
        predicted_sales=predicted_sales_value,
        live_data_used=live_data
    )

if __name__ == "__main__":
    print("Starting FastAPI server at http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)