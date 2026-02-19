#!/usr/bin/env python3
"""
KrishiCopilot – AI Smart Farming Advisor (Hackathon MVP).
Main entrypoint: run with default sample or validate and run with custom inputs.
"""

import os
import sys
from typing import Any, Dict, List, Optional

from krishi.config import (
    DEFAULT_CROP,
    DEFAULT_LOCATION,
    DEFAULT_SOIL,
    DEFAULT_STAGE,
    DEFAULT_WATER,
    MODELS_DIR,
    PLAN_FILENAME,
    SOIL_WATER_HOLDING,
)
from krishi.features import build_features_df, validate_inputs
from krishi.io_utils import save_plan
from krishi.models import get_or_train_models, predict_pest_risk, predict_yield_range
from krishi.recommend import run_recommendations
from krishi.weather import get_weather_forecast


def _print_weather_table(forecast: List[Dict[str, Any]]) -> None:
    print("\n--- 7-Day Weather ---")
    print(f"{'Date':<12} {'Temp (°C)':<14} {'Hum %':<8} {'Rain (mm)':<10} Description")
    print("-" * 60)
    for d in forecast:
        temp = f"{d.get('temp_min', '')}-{d.get('temp_max', '')}"
        print(
            f"{d.get('date', ''):<12} {temp:<14} {d.get('humidity_avg', ''):<8} "
            f"{d.get('rain_mm', 0):<10} {d.get('description', '')}"
        )


def _print_irrigation_table(plan: List[Dict[str, Any]]) -> None:
    print("\n--- 7-Day Irrigation Plan ---")
    print(f"{'Date':<12} {'Action':<10} {'Rain (mm)':<10} {'L/acre':<10} Note")
    print("-" * 60)
    for row in plan:
        print(
            f"{row.get('date', ''):<12} {row.get('action', ''):<10} "
            f"{row.get('rain_mm', 0):<10} {row.get('liters_per_acre', 0):<10} {row.get('note', '')}"
        )


def run(
    location: str = DEFAULT_LOCATION,
    crop: str = DEFAULT_CROP,
    growth_stage: str = DEFAULT_STAGE,
    soil_type: str = DEFAULT_SOIL,
    water_availability: str = DEFAULT_WATER,
    seed: Optional[int] = 42,
) -> Dict[str, Any]:
    """
    Generate or load models, get weather, build features, predict, recommend,
    print summary, and save plan. Returns recommendations dict.
    """
    validate_inputs(crop, growth_stage, soil_type, water_availability)
    print("KrishiCopilot – AI Smart Farming Advisor")
    print("=" * 50)
    print(f"Location: {location} | Crop: {crop} | Stage: {growth_stage} | Soil: {soil_type} | Water: {water_availability}")

    use_api = bool(os.environ.get("OPENWEATHER_API_KEY", "").strip())
    if use_api:
        print("Using OpenWeather API for forecast.")
    else:
        print("Using offline synthetic weather (set OPENWEATHER_API_KEY for real weather).")

    forecast = get_weather_forecast(location, days=7, seed=seed)
    if not forecast:
        print("Error: No weather data.", file=sys.stderr)
        sys.exit(1)

    _print_weather_table(forecast)

    features_df = build_features_df(
        forecast, crop, growth_stage, soil_type, water_availability
    )
    pest_pipe, yield_pipe = get_or_train_models(force_retrain=False)
    pest_risk_class = predict_pest_risk(pest_pipe, features_df)
    yield_low, yield_high = predict_yield_range(yield_pipe, features_df)
    soil_hold = SOIL_WATER_HOLDING.get(soil_type, 0.5)

    recommendations = run_recommendations(
        forecast=forecast,
        features_df=features_df,
        crop=crop,
        growth_stage=growth_stage,
        soil_type=soil_type,
        water_availability=water_availability,
        soil_water_holding=soil_hold,
        pest_risk_class=pest_risk_class,
        yield_low=yield_low,
        yield_high=yield_high,
    )

    pest = recommendations["pest_advice"]
    print("\n--- Pest Risk & Advice ---")
    print(f"  Risk: {pest['risk_level']}")
    print(f"  {pest['summary']}")
    print(f"  Likely pests: {', '.join(pest['likely_pests'])}")
    print(f"  Steps: {pest['prevention_steps']}")

    print("\n--- Fertilizer Recommendation ---")
    print(recommendations["fertilizer"])

    print("\n--- Expected Yield Range ---")
    print(f"  {recommendations['yield_range']}")

    _print_irrigation_table(recommendations["irrigation_plan"])

    plan_path = os.path.join(os.getcwd(), PLAN_FILENAME)
    written = save_plan(
        plan_path,
        location=location,
        crop=crop,
        growth_stage=growth_stage,
        soil_type=soil_type,
        water_availability=water_availability,
        recommendations=recommendations,
        forecast=forecast,
    )
    print(f"\nWeekly plan saved to: {written}")

    return recommendations


def main() -> None:
    """CLI: run with default sample (Warangal, cotton, flowering, black, medium)."""
    run(
        location=DEFAULT_LOCATION,
        crop=DEFAULT_CROP,
        growth_stage=DEFAULT_STAGE,
        soil_type=DEFAULT_SOIL,
        water_availability=DEFAULT_WATER,
        seed=42,
    )


if __name__ == "__main__":
    main()
