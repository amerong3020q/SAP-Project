# KrishiCopilot – AI Smart Farming Advisor (Hackathon MVP)

A **fully offline-capable** Python 3.10+ app that gives farmers:
- 7-day **irrigation schedule** (skips days with predicted rain ≥ 8 mm)
- **Fertilizer** recommendations (stage-based + crop-aware)
- **Pest risk** (LOW/MED/HIGH) with likely pests and prevention steps
- **Expected yield range** (quintals/acre)
- **Weekly action plan** saved to `outputs/plan.txt`

## Quick start

**CLI:**
```bash
pip install -r requirements.txt
python app_cli.py
```

**Web app (Streamlit):**
```bash
pip install -r requirements.txt
streamlit run app_streamlit.py
```
Then open http://localhost:8501 in your browser. Use the sidebar to set location, crop, stage, soil, and water; click **Get recommendations** to see the 7-day weather, pest advice, fertilizer, yield range, and irrigation plan. You can download the weekly plan as `plan.txt`.

Uses default sample: **Warangal, Telangana**; crop **cotton**; stage **flowering**; soil **black**; water **medium**. Models are generated from synthetic data and saved under `outputs/models/` on first run.

## Offline vs real weather

- **Offline (default):** No API key needed. A synthetic 7-day weather generator is used.
- **Optional real weather:** Set env var `OPENWEATHER_API_KEY` to your [OpenWeather](https://openweathermap.org/api) API key; the app will try to fetch forecast and fall back to synthetic if the request fails.

## Allowed inputs

- **Crop:** cotton, paddy, maize, wheat, sugarcane, groundnut, soybean  
- **Growth stage:** sowing, vegetative, flowering, fruiting, harvest  
- **Soil type:** black, red, alluvial, sandy, loam, clay  
- **Water availability:** low, medium, high  

Invalid values produce an error message listing allowed options.

## Project layout

```
app_cli.py           # CLI entrypoint
app_streamlit.py     # Streamlit web app (streamlit run app_streamlit.py)
krishi/
  __init__.py
  config.py           # Mappings and constants
  weather.py          # Offline generator + optional OpenWeather
  features.py         # Feature engineering from 7-day weather
  models.py           # Synthetic data, train, predict (joblib)
  recommend.py        # Irrigation, fertilizer, pest, yield
  io_utils.py         # Save plan to outputs/plan.txt
outputs/              # plan.txt and models/ (created on run)
requirements.txt
README.md
```

## ML models

- **Pest risk:** `RandomForestClassifier` (3 classes: 0=LOW, 1=MED, 2=HIGH), trained on synthetic data.  
- **Yield:** `GradientBoostingRegressor`; output is a **range** (point ± margin), not a single number.

Both use a **Pipeline** with **ColumnTransformer**: `StandardScaler` for numeric features and **OneHotEncoder(handle_unknown="ignore")** for crop, stage, soil, water.

## Feature engineering

Includes: `avg_temp`, `avg_humidity`, `rain_3d`, `rain_7d`, `hot_days`, `soil_water_holding` (from soil type), `water_score` (from water availability), and  
`pest_weather_index = (avg_humidity/100) * (1 + rain_7d/60) * (1 + hot_days/7)`.

## Recommendation logic

- **Irrigation:** Rule-based: skip if rain ≥ 8 mm; else Light/Medium/Heavy from  
  `crop_base_need * stage_mult * water_adj * (1.15 - soil_hold)`, with heat boost if temp ≥ 35°C. Liters ≈ 12000 × units per acre (demo).
- **Fertilizer:** Stage baseline strings + crop-specific notes.
- **Pest advisory:** Crop → top pests; risk level controls message intensity.

## License

MIT (Hackathon MVP).
