"""Synthetic dataset generation, training, and prediction for pest risk and yield."""

import os
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from krishi.config import (
    ALLOWED_CROPS,
    ALLOWED_SOILS,
    ALLOWED_STAGES,
    ALLOWED_WATER,
    MODELS_DIR,
    PEST_MODEL_FILENAME,
    YIELD_MODEL_FILENAME,
)


# Numeric features used in both pipelines (after feature engineering)
NUMERIC_FEATURES = [
    "avg_temp", "avg_humidity", "rain_3d", "rain_7d", "hot_days",
    "soil_water_holding", "water_score", "pest_weather_index",
]
CATEGORICAL_FEATURES = ["crop", "growth_stage", "soil_type", "water_availability"]


def _generate_synthetic_dataset(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)
    rows: List[Dict[str, Any]] = []
    for _ in range(n_samples):
        crop = np.random.choice(ALLOWED_CROPS)
        stage = np.random.choice(ALLOWED_STAGES)
        soil = np.random.choice(ALLOWED_SOILS)
        water = np.random.choice(ALLOWED_WATER)
        avg_temp = float(np.clip(22 + np.random.randn() * 6, 18, 38))
        avg_humidity = float(np.clip(55 + np.random.randn() * 15, 30, 95))
        rain_3d = float(np.random.exponential(5))
        rain_7d = float(np.random.exponential(12))
        hot_days = int(np.clip(np.random.poisson(2), 0, 7))
        soil_hold = {
            "black": 0.85, "red": 0.65, "alluvial": 0.75,
            "sandy": 0.35, "loam": 0.55, "clay": 0.90,
        }.get(soil, 0.5)
        water_score = {"low": 0.35, "medium": 0.65, "high": 0.95}.get(water, 0.5)
        pest_index = (avg_humidity / 100) * (1 + rain_7d / 60) * (1 + hot_days / 7)
        # Synthetic pest risk: 0/1/2
        risk = 0
        if pest_index > 1.2 or hot_days >= 4:
            risk = 2
        elif pest_index > 0.9 or avg_humidity > 75:
            risk = 1
        if np.random.rand() < 0.15:
            risk = min(2, risk + 1)
        # Synthetic yield (quintals per acre range)
        base_yield = 15 + ord(crop[0]) % 15 + ord(stage[0]) % 5
        yield_val = base_yield + np.random.randn() * 4 + (water_score - 0.5) * 10
        yield_val = np.clip(yield_val, 5, 55)
        rows.append({
            "avg_temp": avg_temp,
            "avg_humidity": avg_humidity,
            "rain_3d": rain_3d,
            "rain_7d": rain_7d,
            "hot_days": float(hot_days),
            "soil_water_holding": soil_hold,
            "water_score": water_score,
            "pest_weather_index": round(pest_index, 4),
            "crop": crop,
            "growth_stage": stage,
            "soil_type": soil,
            "water_availability": water,
            "pest_risk": risk,
            "yield_q_per_acre": round(yield_val, 2),
        })
    return pd.DataFrame(rows)


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def train_pest_model(df: pd.DataFrame) -> Pipeline:
    """Train RandomForestClassifier for pest risk (0/1/2)."""
    X = df.drop(columns=["pest_risk", "yield_q_per_acre"])
    y = df["pest_risk"].astype(int)
    preprocessor = _build_preprocessor()
    clf = RandomForestClassifier(n_estimators=80, max_depth=8, random_state=42)
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", clf),
    ])
    pipe.fit(X, y)
    return pipe


def train_yield_model(df: pd.DataFrame) -> Pipeline:
    """Train GradientBoostingRegressor for yield (quintals/acre)."""
    X = df.drop(columns=["pest_risk", "yield_q_per_acre"])
    y = df["yield_q_per_acre"]
    preprocessor = _build_preprocessor()
    reg = GradientBoostingRegressor(n_estimators=80, max_depth=5, random_state=42)
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", reg),
    ])
    pipe.fit(X, y)
    return pipe


def ensure_models_dir() -> str:
    path = os.path.join(os.getcwd(), MODELS_DIR)
    os.makedirs(path, exist_ok=True)
    return path


def save_models(pest_pipe: Pipeline, yield_pipe: Pipeline) -> Tuple[str, str]:
    """Save both models to outputs/models/; return paths used."""
    base = ensure_models_dir()
    pest_path = os.path.join(base, PEST_MODEL_FILENAME)
    yield_path = os.path.join(base, YIELD_MODEL_FILENAME)
    joblib.dump(pest_pipe, pest_path)
    joblib.dump(yield_pipe, yield_path)
    return pest_path, yield_path


def load_models() -> Tuple[Optional[Pipeline], Optional[Pipeline]]:
    """Load pest and yield models from outputs/models/ if present."""
    base = os.path.join(os.getcwd(), MODELS_DIR)
    pest_path = os.path.join(base, PEST_MODEL_FILENAME)
    yield_path = os.path.join(base, YIELD_MODEL_FILENAME)
    pest_pipe = joblib.load(pest_path) if os.path.isfile(pest_path) else None
    yield_pipe = joblib.load(yield_path) if os.path.isfile(yield_path) else None
    return pest_pipe, yield_pipe


def get_or_train_models(force_retrain: bool = False) -> Tuple[Pipeline, Pipeline]:
    """
    Load models from disk if present; otherwise generate synthetic data,
    train both models, and save. Returns (pest_pipeline, yield_pipeline).
    """
    if not force_retrain:
        pest_pipe, yield_pipe = load_models()
        if pest_pipe is not None and yield_pipe is not None:
            return pest_pipe, yield_pipe
    df = _generate_synthetic_dataset(n_samples=1200, seed=42)
    pest_pipe = train_pest_model(df)
    yield_pipe = train_yield_model(df)
    save_models(pest_pipe, yield_pipe)
    return pest_pipe, yield_pipe


def predict_pest_risk(pipe: Pipeline, X: pd.DataFrame) -> int:
    """Predict pest risk class 0/1/2 for one or more rows."""
    pred = pipe.predict(X)
    if hasattr(pred, "__len__") and len(pred):
        return int(pred[0])
    return int(pred)


def predict_yield(pipe: Pipeline, X: pd.DataFrame) -> float:
    """Predict yield (quintals/acre) for one row."""
    pred = pipe.predict(X)
    if hasattr(pred, "__len__") and len(pred):
        return float(pred[0])
    return float(pred)


def predict_yield_range(pipe: Pipeline, X: pd.DataFrame, margin_frac: float = 0.15) -> Tuple[float, float]:
    """
    Return (low, high) yield range (quintals/acre) using point prediction ± margin.
    """
    point = predict_yield(pipe, X)
    delta = max(point * margin_frac, 2.0)
    return (max(0, point - delta), point + delta)
