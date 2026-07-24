"""
Fetch weather from OpenWeather and google trends via pytrends.
"""
import os
import time
import pandas as pd
from pytrends.request import TrendReq
import requests
from src.config import OPENWEATHER_API_KEY, PROC_DIR

def fetch_trends(keyword, start_date, end_date, geo='US'):
    pytrends = TrendReq()
    timeframe = f"{start_date} {end_date}"
    pytrends.build_payload([keyword], cat=0, timeframe=timeframe, geo=geo, gprop='')
    df = pytrends.interest_over_time()
    if not df.empty:
        df = df.reset_index()[["date", keyword]]
        df.rename(columns={"date": "Date", keyword: "trend_index"}, inplace=True)
    return df

def fetch_weather_for_dates(lat, lon, start_date, end_date):
    # uses OpenWeather One Call API (historical) - simplified usage example
    if not OPENWEATHER_API_KEY:
        raise RuntimeError("Set OPENWEATHER_API_KEY in env to fetch weather")
    start_ts = int(pd.to_datetime(start_date).timestamp())
    end_ts = int(pd.to_datetime(end_date).timestamp())
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    records = []
    for d in dates:
        ts = int(pd.to_datetime(d).timestamp())
        url = f"https://api.openweathermap.org/data/2.5/onecall/timemachine?lat={lat}&lon={lon}&dt={ts}&appid={OPENWEATHER_API_KEY}&units=metric"
        r = requests.get(url)
        if r.status_code == 200:
            j = r.json()
            # take daily temps as hourly mean
            temps = [h.get("temp") for h in j.get("hourly", []) if "temp" in h]
            temp_mean = sum(temps)/len(temps) if temps else None
            rain = sum(h.get("rain", {}).get("1h", 0) if isinstance(h.get("rain", {}), dict) else 0 for h in j.get("hourly", []))
            records.append({"Date": d.date(), "temperature": temp_mean, "rainfall_mm": rain})
        time.sleep(1)  # be kind to API
    return pd.DataFrame(records)
