"""Mappings and constants for KrishiCopilot."""

from typing import Dict, List

# Allowed values for validation
ALLOWED_CROPS: List[str] = [
    "cotton", "paddy", "maize", "wheat", "sugarcane", "groundnut", "soybean"
]
ALLOWED_STAGES: List[str] = [
    "sowing", "vegetative", "flowering", "fruiting", "harvest"
]
ALLOWED_SOILS: List[str] = [
    "black", "red", "alluvial", "sandy", "loam", "clay"
]
ALLOWED_WATER: List[str] = ["low", "medium", "high"]

# Soil type -> water holding capacity (relative 0–1 scale for formula)
SOIL_WATER_HOLDING: Dict[str, float] = {
    "black": 0.85,
    "red": 0.65,
    "alluvial": 0.75,
    "sandy": 0.35,
    "loam": 0.55,
    "clay": 0.90,
}

# Water availability -> score for models (0–1)
WATER_SCORE: Dict[str, float] = {
    "low": 0.35,
    "medium": 0.65,
    "high": 0.95,
}

# Growth stage -> multiplier for irrigation (stage_mult)
STAGE_IRRIGATION_MULT: Dict[str, float] = {
    "sowing": 0.6,
    "vegetative": 0.9,
    "flowering": 1.2,
    "fruiting": 1.1,
    "harvest": 0.5,
}

# Crop base water need (relative units per day)
CROP_BASE_WATER_NEED: Dict[str, float] = {
    "cotton": 1.0,
    "paddy": 1.4,
    "maize": 1.0,
    "wheat": 0.9,
    "sugarcane": 1.3,
    "groundnut": 0.85,
    "soybean": 0.95,
}

# Stage-based fertilizer baseline strings
STAGE_FERTILIZER: Dict[str, str] = {
    "sowing": "Apply basal dose: NPK 19:19:19 or DAP + potash. Ensure good seed-bed moisture.",
    "vegetative": "Top-dress with urea or NPK; focus on nitrogen for canopy. Split application preferred.",
    "flowering": "Reduce N; increase P and K. Foliar spray of micronutrients (Zn, B) if deficient.",
    "fruiting": "Potash emphasis; avoid excess nitrogen. Calcium spray to reduce fruit disorders.",
    "harvest": "Minimal fertilizer; stop N 2–3 weeks before harvest. Post-harvest soil test recommended.",
}

# Crop-specific fertilizer notes (appended to stage baseline)
CROP_FERTILIZER_NOTES: Dict[str, str] = {
    "cotton": "Cotton: Bt cotton needs balanced K at flowering. Watch for Mg in black soil.",
    "paddy": "Paddy: Split N in 3–4 doses. Zinc sulphate if soil is alkaline.",
    "maize": "Maize: High N demand in vegetative stage. Side-dress at knee-high.",
    "wheat": "Wheat: First irrigation at crown root; avoid late N to prevent lodging.",
    "sugarcane": "Sugarcane: Heavy feeder; apply in splits. Ratoon needs early N.",
    "groundnut": "Groundnut: Calcium and gypsum at pegging. Avoid excess N for pod fill.",
    "soybean": "Soybean: Inoculate rhizobium if first time. P and K at sowing; minimal N.",
}

# Crop -> top likely pests (for advisory)
CROP_PESTS: Dict[str, List[str]] = {
    "cotton": ["bollworm", "aphids", "whitefly", "spodoptera"],
    "paddy": ["stem borer", "leafhopper", "brown planthopper", "blast"],
    "maize": ["stem borer", "fall armyworm", "aphids"],
    "wheat": ["aphids", "rust", "termites"],
    "sugarcane": ["borer", "whitefly", "scale"],
    "groundnut": ["leaf miner", "aphids", "leaf spot"],
    "soybean": ["defoliators", "stem fly", "aphids"],
}

# Risk level -> message intensity / prevention steps
PEST_RISK_PREVENTION: Dict[int, Dict[str, str]] = {
    0: {
        "level": "LOW",
        "summary": "Low pest pressure expected. Maintain field hygiene and scout weekly.",
        "steps": "Scout twice weekly; remove weeds and crop residue; avoid excess nitrogen.",
    },
    1: {
        "level": "MEDIUM",
        "summary": "Moderate pest risk. Timely scouting and threshold-based sprays recommended.",
        "steps": "Scout every 3–4 days; use yellow sticky traps for sucking pests; apply biopesticides at ETL; keep buffer strips.",
    },
    2: {
        "level": "HIGH",
        "summary": "High pest risk. Proactive IPM and ready-to-use interventions advised.",
        "steps": "Daily scouting; deploy pheromone traps; apply recommended insecticide at first sign; avoid broad-spectrum sprays to protect natural enemies; consider need-based second spray.",
    },
}

# Model paths (relative to project root or cwd)
MODELS_DIR: str = "outputs/models"
PEST_MODEL_FILENAME: str = "pest_risk_model.joblib"
YIELD_MODEL_FILENAME: str = "yield_regressor_model.joblib"
PLAN_FILENAME: str = "outputs/plan.txt"

# Demo default input
DEFAULT_LOCATION: str = "Warangal, Telangana"
DEFAULT_CROP: str = "cotton"
DEFAULT_STAGE: str = "flowering"
DEFAULT_SOIL: str = "black"
DEFAULT_WATER: str = "medium"

# Irrigation output: liters per "unit" (demo: 12000 L per acre per unit)
LITERS_PER_UNIT_PER_ACRE: float = 12000.0

# Rain threshold (mm) to skip irrigation
RAIN_SKIP_MM: float = 8.0

# Heat boost threshold (°C)
HEAT_BOOST_TEMP_C: float = 35.0

# Irrigation intensity buckets (after computing need)
LIGHT_CUTOFF: float = 0.4
MEDIUM_CUTOFF: float = 0.75
