"""Irrigation plan, fertilizer, pest advice, and yield range recommendations."""

from typing import Any, Dict, List, Tuple

import pandas as pd

from krishi.config import (
    CROP_BASE_WATER_NEED,
    CROP_FERTILIZER_NOTES,
    CROP_PESTS,
    HEAT_BOOST_TEMP_C,
    LITERS_PER_UNIT_PER_ACRE,
    LIGHT_CUTOFF,
    MEDIUM_CUTOFF,
    PEST_RISK_PREVENTION,
    RAIN_SKIP_MM,
    STAGE_FERTILIZER,
    STAGE_IRRIGATION_MULT,
)


def irrigation_plan(
    forecast: List[Dict[str, Any]],
    crop: str,
    growth_stage: str,
    soil_type: str,
    water_availability: str,
    soil_water_holding: float,
) -> List[Dict[str, Any]]:
    """
    Rule-based 7-day irrigation: skip if rain_mm >= 8; else Light/Medium/Heavy
    using crop_base_need * stage_mult * water_adj * (1.15 - soil_hold), heat boost if temp >= 35.
    Returns list of {date, action, rain_mm, liters_per_acre, note}.
    """
    base_need = CROP_BASE_WATER_NEED.get(crop, 1.0)
    stage_mult = STAGE_IRRIGATION_MULT.get(growth_stage, 1.0)
    water_adj = 0.7 if water_availability == "low" else (1.0 if water_availability == "medium" else 1.2)
    soil_factor = max(0.2, 1.15 - soil_water_holding)
    plan: List[Dict[str, Any]] = []
    for day in forecast:
        rain_mm = day.get("rain_mm", 0)
        temp_max = day.get("temp_max", 30)
        date_str = day.get("date", "")
        if rain_mm >= RAIN_SKIP_MM:
            plan.append({
                "date": date_str,
                "action": "SKIP",
                "rain_mm": rain_mm,
                "liters_per_acre": 0,
                "note": "Rain predicted; skip irrigation.",
            })
            continue
        units = base_need * stage_mult * water_adj * soil_factor
        if temp_max >= HEAT_BOOST_TEMP_C:
            units *= 1.2
        if units < LIGHT_CUTOFF:
            intensity = "Light"
        elif units < MEDIUM_CUTOFF:
            intensity = "Medium"
        else:
            intensity = "Heavy"
        liters = int(units * LITERS_PER_UNIT_PER_ACRE)
        plan.append({
            "date": date_str,
            "action": intensity,
            "rain_mm": rain_mm,
            "liters_per_acre": liters,
            "note": f"{intensity} irrigation recommended.",
        })
    return plan


def fertilizer_recommendation(growth_stage: str, crop: str) -> str:
    """Stage-based baseline + crop-specific notes."""
    baseline = STAGE_FERTILIZER.get(growth_stage, "Maintain balanced nutrition; soil test if unsure.")
    note = CROP_FERTILIZER_NOTES.get(crop, "")
    if note:
        return baseline + "\n" + note
    return baseline


def pest_advice(
    risk_class: int,
    crop: str,
) -> Dict[str, Any]:
    """Map risk 0/1/2 to level, summary, steps; add likely pests for crop."""
    info = PEST_RISK_PREVENTION.get(risk_class, PEST_RISK_PREVENTION[0])
    pests = CROP_PESTS.get(crop, [])
    return {
        "risk_level": info["level"],
        "summary": info["summary"],
        "prevention_steps": info["steps"],
        "likely_pests": pests,
    }


def yield_range_display(low: float, high: float) -> str:
    """Format yield range for display (quintals/acre)."""
    return f"{low:.1f}–{high:.1f} quintals/acre (expected range)"


def run_recommendations(
    forecast: List[Dict[str, Any]],
    features_df: pd.DataFrame,
    crop: str,
    growth_stage: str,
    soil_type: str,
    water_availability: str,
    soil_water_holding: float,
    pest_risk_class: int,
    yield_low: float,
    yield_high: float,
) -> Dict[str, Any]:
    """Build full recommendation bundle: irrigation table, fertilizer text, pest advice, yield range."""
    irr = irrigation_plan(
        forecast, crop, growth_stage, soil_type, water_availability, soil_water_holding
    )
    fert = fertilizer_recommendation(growth_stage, crop)
    pest = pest_advice(pest_risk_class, crop)
    return {
        "irrigation_plan": irr,
        "fertilizer": fert,
        "pest_advice": pest,
        "yield_range": yield_range_display(yield_low, yield_high),
        "yield_low": yield_low,
        "yield_high": yield_high,
    }
