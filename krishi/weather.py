"""Offline 7-day weather generator and optional OpenWeather API fetch."""

import os
import random
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np


def _set_seed_for_reproducibility(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)


def generate_synthetic_forecast(
    location: str,
    days: int = 7,
    seed: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Generate synthetic 7-day weather forecast for offline use.
    Returns list of dicts with date, temp_min, temp_max, humidity_avg, rain_mm, description.
    """
    if seed is not None:
        _set_seed_for_reproducibility(seed)
    base_date = datetime.now().date()
    forecast: List[Dict[str, Any]] = []
    for i in range(days):
        d = base_date + timedelta(days=i)
        temp_min = float(np.clip(20 + np.random.randn() * 4, 15, 28))
        temp_max = float(np.clip(temp_min + 8 + np.random.randn() * 3, 28, 42))
        humidity_avg = float(np.clip(50 + np.random.randn() * 15, 30, 95))
        # Some days with rain
        rain_mm = float(np.random.exponential(2.0))
        if np.random.rand() > 0.6:
            rain_mm = 0.0
        elif np.random.rand() > 0.7:
            rain_mm = min(rain_mm + np.random.uniform(5, 25), 60)
        rain_mm = round(rain_mm, 1)
        desc = "Rain" if rain_mm >= 0.5 else ("Clear" if temp_max > 35 else "Partly cloudy")
        forecast.append({
            "date": d.isoformat(),
            "temp_min": round(temp_min, 1),
            "temp_max": round(temp_max, 1),
            "humidity_avg": round(humidity_avg, 1),
            "rain_mm": rain_mm,
            "description": desc,
        })
    return forecast


def fetch_openweather_forecast(
    location: str,
    api_key: str,
    days: int = 7,
) -> List[Dict[str, Any]]:
    """
    Fetch 7-day forecast from OpenWeather (One Call 3.0 or 2.5).
    On failure returns empty list; caller should fall back to synthetic.
    """
    try:
        import requests
    except ImportError:
        return []

    # Geocode then forecast; use free tier compatible endpoint
    # OpenWeather 5-day forecast by city name (no lat/lon needed)
    base = "https://api.openweathermap.org/data/2.5"
    geo_url = f"{base}/weather?q={location}&appid={api_key}&units=metric"
    try:
        r = requests.get(geo_url, timeout=10)
        r.raise_for_status()
        data = r.json()
        lat = data["coord"]["lat"]
        lon = data["coord"]["lon"]
    except Exception:
        return []

    # One Call 2.5 returns daily for 7 days (requires subscription); 5-day forecast is free
    forecast_url = f"{base}/forecast?lat={lat}&lon={lon}&appid={api_key}&units=metric"
    try:
        r = requests.get(forecast_url, timeout=10)
        r.raise_for_status()
        data = r.json()
    except Exception:
        return []

    # Aggregate 3h list into daily (up to 7 days)
    daily: Dict[str, Dict[str, Any]] = {}
    for item in data.get("list", [])[:56]:  # 8 * 7 = 56 slots for 7 days
        dt_str = item.get("dt_txt", "")[:10]
        if not dt_str:
            continue
        if dt_str not in daily:
            daily[dt_str] = {
                "temp_min": item["main"]["temp_min"],
                "temp_max": item["main"]["temp_max"],
                "humidity": [],
                "rain_mm": 0.0,
            }
        daily[dt_str]["temp_min"] = min(daily[dt_str]["temp_min"], item["main"]["temp_min"])
        daily[dt_str]["temp_max"] = max(daily[dt_str]["temp_max"], item["main"]["temp_max"])
        daily[dt_str]["humidity"].append(item["main"]["humidity"])
        daily[dt_str]["rain_mm"] += item.get("rain", {}).get("3h", 0) / 3.0  # per hour * 3

    result: List[Dict[str, Any]] = []
    for dt_str in sorted(daily.keys())[:days]:
        row = daily[dt_str]
        hum = sum(row["humidity"]) / len(row["humidity"]) if row["humidity"] else 50
        result.append({
            "date": dt_str,
            "temp_min": round(row["temp_min"], 1),
            "temp_max": round(row["temp_max"], 1),
            "humidity_avg": round(hum, 1),
            "rain_mm": round(row["rain_mm"], 1),
            "description": "Rain" if row["rain_mm"] >= 0.5 else "Clear",
        })
    return result


def get_weather_forecast(
    location: str,
    days: int = 7,
    seed: Optional[int] = 42,
) -> List[Dict[str, Any]]:
    """
    Get 7-day weather: use OpenWeather if OPENWEATHER_API_KEY is set and valid;
    otherwise use synthetic forecast.
    """
    api_key = os.environ.get("OPENWEATHER_API_KEY", "").strip()
    if api_key:
        forecast = fetch_openweather_forecast(location, api_key, days=days)
        if forecast:
            return forecast
    return generate_synthetic_forecast(location, days=days, seed=seed)
