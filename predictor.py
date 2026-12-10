"""Prediction helpers used by app.py (kept separate so they can be tested without Streamlit)."""
from pathlib import Path
import datetime as dt

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
MODEL_PATH = HERE / "house_price_model.joblib"
ZIP_PATH = HERE / "zip_defaults.csv"

# The model learned prices from May 2014 to May 2015 sales.
DATA_START = dt.date(2014, 5, 2)
DATA_END = dt.date(2015, 5, 27)
INPUT_COLUMNS = ["date", "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "waterfront",
                 "view", "condition", "grade", "sqft_above", "sqft_basement", "yr_built", "yr_renovated",
                 "zipcode", "lat", "long", "sqft_living15", "sqft_lot15"]


def load_model():
    return joblib.load(MODEL_PATH)


def load_zip_defaults():
    return pd.read_csv(ZIP_PATH).set_index("zipcode")


def build_input(house: dict, zip_defaults: pd.DataFrame) -> pd.DataFrame:
    """Turn the form values into the raw columns the model expects.

    Missing neighbourhood values (lat/long, neighbours' sizes) fall back to the
    zipcode's typical values. sqft_above is derived from living area minus basement.
    """
    z = zip_defaults.loc[int(house["zipcode"])]
    sale_date = house.get("sale_date") or DATA_END
    sqft_living = float(house["sqft_living"])
    sqft_basement = float(min(house.get("sqft_basement", 0), sqft_living))
    row = {
        "date": pd.Timestamp(sale_date).strftime("%Y%m%dT000000"),
        "bedrooms": int(house["bedrooms"]),
        "bathrooms": float(house["bathrooms"]),
        "sqft_living": sqft_living,
        "sqft_lot": float(house["sqft_lot"]),
        "floors": float(house["floors"]),
        "waterfront": int(bool(house.get("waterfront", 0))),
        "view": int(house.get("view", 0)),
        "condition": int(house.get("condition", 3)),
        "grade": int(house.get("grade", 7)),
        "sqft_above": sqft_living - sqft_basement,
        "sqft_basement": sqft_basement,
        "yr_built": int(house["yr_built"]),
        "yr_renovated": int(house.get("yr_renovated") or 0),
        "zipcode": int(house["zipcode"]),
        "lat": float(house.get("lat") or z["lat"]),
        "long": float(house.get("long") or z["long"]),
        "sqft_living15": float(house.get("sqft_living15") or z["sqft_living15"]),
        "sqft_lot15": float(house.get("sqft_lot15") or z["sqft_lot15"]),
    }
    return pd.DataFrame([row])[INPUT_COLUMNS]


# 80% range from the model's cross-validated errors: in 80% of held-out sales the
# actual price was between 0.843x and 1.174x the prediction (error_band.json).
BAND_LOW, BAND_HIGH = 0.843, 1.174


def predict_price(model, X: pd.DataFrame):
    price = float(model.predict(X)[0])
    return price, price * BAND_LOW, price * BAND_HIGH


def validate(house: dict) -> list:
    """Return a list of warnings for unusual inputs (prediction still runs)."""
    w = []
    if house["sqft_living"] > 8000:
        w.append("Living area above 8,000 sq ft is rare in the training data; the estimate is less reliable.")
    if house.get("sqft_basement", 0) > house["sqft_living"]:
        w.append("Basement area is larger than total living area; it was capped at the living area.")
    if house.get("yr_renovated") and house["yr_renovated"] < house["yr_built"]:
        w.append("Renovation year is before the build year.")
    if house["grade"] >= 12 or house.get("waterfront"):
        w.append("Luxury and waterfront homes are rare in the data; expect a wider error range.")
    if house["bedrooms"] > 8:
        w.append("More than 8 bedrooms is very rare in the data.")
    return w


def fallback_estimate(house: dict, zip_defaults: pd.DataFrame) -> float:
    """Backup used only if the neural network cannot be loaded: zipcode median price per sq ft x living area.
    Much less accurate than the model (it ignores quality, age, view, etc.)."""
    return float(zip_defaults.loc[int(house["zipcode"]), "median_ppsf"] * float(house["sqft_living"]))
