"""Save weekly action plan to outputs/plan.txt."""

import os
from typing import Any, Dict, List


def format_plan_text(
    location: str,
    crop: str,
    growth_stage: str,
    soil_type: str,
    water_availability: str,
    recommendations: Dict[str, Any],
    forecast: List[Dict[str, Any]],
) -> str:
    """Build full weekly plan as a single string for plan.txt."""
    lines: List[str] = []
    lines.append("=" * 60)
    lines.append("KrishiCopilot – Weekly Action Plan")
    lines.append("=" * 60)
    lines.append(f"Location: {location}")
    lines.append(f"Crop: {crop} | Stage: {growth_stage} | Soil: {soil_type} | Water: {water_availability}")
    lines.append("")
    lines.append("--- 7-Day Weather ---")
    for d in forecast:
        lines.append(
            f"  {d.get('date', '')}: {d.get('temp_min', '')}–{d.get('temp_max', '')}°C, "
            f"Hum {d.get('humidity_avg', '')}%, Rain {d.get('rain_mm', 0)} mm, {d.get('description', '')}"
        )
    lines.append("")
    lines.append("--- Irrigation Schedule ---")
    for row in recommendations.get("irrigation_plan", []):
        lines.append(
            f"  {row.get('date', '')}: {row.get('action', '')} "
            f"(rain {row.get('rain_mm', 0)} mm) → {row.get('liters_per_acre', 0)} L/acre. {row.get('note', '')}"
        )
    lines.append("")
    lines.append("--- Fertilizer ---")
    lines.append(recommendations.get("fertilizer", ""))
    lines.append("")
    pest = recommendations.get("pest_advice", {})
    lines.append("--- Pest Advisory ---")
    lines.append(f"  Risk: {pest.get('risk_level', 'N/A')}")
    lines.append(f"  {pest.get('summary', '')}")
    lines.append(f"  Likely pests: {', '.join(pest.get('likely_pests', []))}")
    lines.append(f"  Steps: {pest.get('prevention_steps', '')}")
    lines.append("")
    lines.append("--- Expected Yield ---")
    lines.append(f"  {recommendations.get('yield_range', 'N/A')}")
    lines.append("")
    lines.append("=" * 60)
    return "\n".join(lines)


def save_plan(
    filepath: str,
    location: str,
    crop: str,
    growth_stage: str,
    soil_type: str,
    water_availability: str,
    recommendations: Dict[str, Any],
    forecast: List[Dict[str, Any]],
) -> str:
    """
    Write weekly plan to filepath; create parent dirs if needed.
    Returns absolute path of written file.
    """
    dirpath = os.path.dirname(filepath)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)
    text = format_plan_text(
        location, crop, growth_stage, soil_type, water_availability,
        recommendations, forecast,
    )
    abs_path = os.path.abspath(filepath)
    with open(abs_path, "w", encoding="utf-8") as f:
        f.write(text)
    return abs_path
