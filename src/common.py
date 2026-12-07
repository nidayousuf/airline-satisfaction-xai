"""Shared feature definitions and data cleaning for the Airline Passenger Satisfaction project.

All cleaning here is deterministic (fixed mappings, no statistics learned from data),
so applying it before the train/validation split cannot leak information.
Anything that *learns* from data (imputation, scaling) lives inside sklearn Pipelines.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
EXPERIMENTS = ROOT / "experiments"
RANDOM_STATE = 42

# Original Kaggle column name -> short internal name (LightGBM/XGBoost dislike spaces and '/')
RENAME = {
    "Gender": "gender",
    "Customer Type": "customer_type",
    "Age": "age",
    "Type of Travel": "travel_type",
    "Class": "travel_class",
    "Flight Distance": "flight_distance",
    "Inflight wifi service": "wifi",
    "Departure/Arrival time convenient": "time_convenient",
    "Ease of Online booking": "online_booking",
    "Gate location": "gate_location",
    "Food and drink": "food_drink",
    "Online boarding": "online_boarding",
    "Seat comfort": "seat_comfort",
    "Inflight entertainment": "entertainment",
    "On-board service": "onboard_service",
    "Leg room service": "leg_room",
    "Baggage handling": "baggage",
    "Checkin service": "checkin",
    "Inflight service": "inflight_service",
    "Cleanliness": "cleanliness",
    "Departure Delay in Minutes": "departure_delay",
    "Arrival Delay in Minutes": "arrival_delay",
}
DISPLAY = {v: k for k, v in RENAME.items()}  # internal -> human-readable

PROFILE = ["gender", "customer_type", "age", "travel_type", "travel_class", "flight_distance"]
RATINGS = ["wifi", "time_convenient", "online_booking", "gate_location", "food_drink",
           "online_boarding", "seat_comfort", "entertainment", "onboard_service", "leg_room",
           "baggage", "checkin", "inflight_service", "cleanliness"]
DELAYS = ["departure_delay", "arrival_delay"]
FEATURES = PROFILE + RATINGS + DELAYS  # 22 input features

# Deterministic encodings (no one-hot -> explanations map 1:1 to the original inputs)
CATEGORY_MAPS = {
    "gender": {"Female": 0, "Male": 1},
    "customer_type": {"disloyal Customer": 0, "Loyal Customer": 1},
    "travel_type": {"Personal Travel": 0, "Business travel": 1},
    "travel_class": {"Eco": 0, "Eco Plus": 1, "Business": 2},
}
CATEGORICAL = list(CATEGORY_MAPS)
TARGET = "satisfied"


def load_raw(split: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"{split}.csv")


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Drop index/ID columns, rename, encode categoricals, build binary target.

    Rating value 0 means "Not applicable" in the survey. It is kept as its own value:
    tree models can split it off, and the report discusses it.
    Missing Arrival Delay values are left as NaN and imputed inside the pipeline.
    """
    df = df.drop(columns=["Unnamed: 0", "id"], errors="ignore").rename(columns=RENAME)
    for col, mapping in CATEGORY_MAPS.items():
        df[col] = df[col].map(mapping).astype(int)
    y = (df.pop("satisfaction") == "satisfied").astype(int).rename(TARGET)
    return df[FEATURES].astype(float), y
