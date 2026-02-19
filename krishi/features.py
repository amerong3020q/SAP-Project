"""Feature engineering from 7-day weather and user inputs."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from krishi.config import (
    ALLOWED_CROPS,
    ALLOWED_SOILS,
    ALLOWED_STAGES,
    ALLOWED_WATER,
    SOIL_WATER_HOLDING,
    WATER_SCORE,
)


def _hot_days(forecast: List[Dict[str, Any]], threshold: float = 35.0) -> int:
    return sum(1 for d in forecast if d.get("temp_max", 0) >= threshold)


def _rain_3d(forecast: List[Dict[str, Any]]) -> float:
    return sum(d.get("rain_mm", 0) for d in forecast[:3])


def _rain_7d(forecast: List[Dict[str, Any]]) -> float:
    return sum(d.get("rain_mm", 0) for d in forecast)


def build_features_df(
    forecast: List[Dict[str, Any]],
    crop: str,
    growth_stage: str,
    soil_type: str,
    water_availability: str,
) -> pd.DataFrame:
    """
    Build a single-row DataFrame with all features for ML and recommendation.
    Includes: avg_temp, avg_humidity, rain_3d, rain_7d, hot_days,
    soil_water_holding, water_score, pest_weather_index, plus one-hot style
    crop, stage, soil, water.
    """
    if not forecast:
        raise ValueError("Forecast cannot be empty")
    temps = [d.get("temp_max", 0) for d in forecast]
    hums = [d.get("humidity_avg", 50) for d in forecast]
    avg_temp = float(np.mean(temps))
    avg_humidity = float(np.mean(hums))
    rain_3d = _rain_3d(forecast)
    rain_7d = _rain_7d(forecast)
    hot_days = _hot_days(forecast)
    soil_hold = SOIL_WATER_HOLDING.get(soil_type, 0.5)
    water_score = WATER_SCORE.get(water_availability, 0.5)
    pest_weather_index = (avg_humidity / 100.0) * (1.0 + rain_7d / 60.0) * (1.0 + hot_days / 7.0)

    row = {
        "avg_temp": avg_temp,
        "avg_humidity": avg_humidity,
        "rain_3d": rain_3d,
        "rain_7d": rain_7d,
        "hot_days": float(hot_days),
        "soil_water_holding": soil_hold,
        "water_score": water_score,
        "pest_weather_index": round(pest_weather_index, 4),
        "crop": crop,
        "growth_stage": growth_stage,
        "soil_type": soil_type,
        "water_availability": water_availability,
    }
    return pd.DataFrame([row])


def validate_inputs(
    crop: str,
    growth_stage: str,
    soil_type: str,
    water_availability: str,
) -> None:
    """Raise ValueError with allowed values if any input is invalid."""
    errs: List[str] = []
    if crop not in ALLOWED_CROPS:
        errs.append(f"crop must be one of: {ALLOWED_CROPS}")
    if growth_stage not in ALLOWED_STAGES:
        errs.append(f"growth_stage must be one of: {ALLOWED_STAGES}")
    if soil_type not in ALLOWED_SOILS:
        errs.append(f"soil_type must be one of: {ALLOWED_SOILS}")
    if water_availability not in ALLOWED_WATER:
        errs.append(f"water_availability must be one of: {ALLOWED_WATER}")
    if errs:
        raise ValueError("Invalid inputs:\n" + "\n".join(errs))
