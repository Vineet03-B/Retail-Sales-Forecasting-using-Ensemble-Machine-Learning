# basic configurable constants
import os
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")  # set if you want weather
