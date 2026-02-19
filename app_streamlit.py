#!/usr/bin/env python3
"""
KrishiCopilot – AI Smart Farming Advisor (Modern Dashboard).
Run: streamlit run app_streamlit.py
"""

import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
from PIL import Image

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

from krishi.config import (
    ALLOWED_CROPS,
    ALLOWED_SOILS,
    ALLOWED_STAGES,
    ALLOWED_WATER,
    DEFAULT_CROP,
    DEFAULT_LOCATION,
    DEFAULT_SOIL,
    DEFAULT_STAGE,
    DEFAULT_WATER,
    PLAN_FILENAME,
    SOIL_WATER_HOLDING,
)
from krishi.features import build_features_df, validate_inputs
from krishi.io_utils import format_plan_text, save_plan
from krishi.models import get_or_train_models, predict_pest_risk, predict_yield_range
from krishi.recommend import run_recommendations
from krishi.weather import get_weather_forecast
from krishi.vision import analyze_image_with_hf

st.set_page_config(
    page_title="KrishiCopilot – Smart Farming",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Modern UI: glassmorphism, typography, refined palette
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  /* Base */
  .stApp { 
    background: linear-gradient(160deg, #f0fdf4 0%, #ecfdf5 30%, #f8fafc 70%);
    font-family: 'Plus Jakarta Sans', -apple-system, sans-serif !important;
  }
  /* Slightly tighter layout like modern dashboards */
  .block-container { padding-top: 1.25rem; padding-bottom: 2.25rem; max-width: 1200px; }
  /* Sidebar: modern dark green */
  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #134e4a 100%) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
  }
  [data-testid="stSidebar"] .stMarkdown { color: #e2e8f0 !important; }
  [data-testid="stSidebar"] label { color: #94a3b8 !important; font-weight: 500 !important; }
  [data-testid="stSidebar"] .stSelectbox > div { background: rgba(255,255,255,0.06) !important; border-radius: 10px !important; }
  [data-testid="stSidebar"] input { background: rgba(255,255,255,0.06) !important; border-radius: 10px !important; color: #f1f5f9 !important; border: 1px solid rgba(255,255,255,0.1) !important; }
  [data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg, #10b981 0%, #059669 100%) !important;
    color: #fff !important; border: none !important; border-radius: 10px !important;
    font-weight: 600 !important; padding: 0.6rem 1rem !important;
    box-shadow: 0 4px 14px rgba(16, 185, 129, 0.4) !important;
  }
  [data-testid="stSidebar"] .stButton > button:hover { box-shadow: 0 6px 20px rgba(16, 185, 129, 0.5) !important; }
  /* Glass card */
  .glass-card {
    background: rgba(255, 255, 255, 0.85);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-radius: 16px;
    padding: 1.5rem;
    box-shadow: 0 4px 24px rgba(0,0,0,0.06), 0 1px 3px rgba(0,0,0,0.04);
    border: 1px solid rgba(255,255,255,0.6);
    margin-bottom: 1.25rem;
  }
  .glass-card h3 { color: #0f172a; font-size: 0.95rem; font-weight: 700; margin-bottom: 0.75rem; letter-spacing: -0.02em; }
  /* KPI modern */
  .kpi-modern {
    background: rgba(255, 255, 255, 0.9);
    backdrop-filter: blur(10px);
    border-radius: 16px;
    padding: 1.25rem;
    box-shadow: 0 4px 20px rgba(0,0,0,0.06);
    border: 1px solid rgba(255,255,255,0.7);
    text-align: center;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
  }
  .kpi-modern:hover { transform: translateY(-2px); box-shadow: 0 8px 28px rgba(0,0,0,0.08); }
  .kpi-modern .val { font-size: 1.85rem; font-weight: 800; color: #0f172a; letter-spacing: -0.03em; line-height: 1.2; }
  .kpi-modern .lbl { font-size: 0.8rem; color: #64748b; margin-top: 0.35rem; font-weight: 500; }
  .kpi-modern .sub { font-size: 0.75rem; color: #10b981; margin-top: 0.25rem; }
  /* Map / hero block */
  .hero-map {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.12) 0%, rgba(5, 150, 105, 0.08) 100%);
    border-radius: 16px;
    height: 280px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #0f172a;
    font-weight: 700;
    font-size: 1rem;
    border: 1px dashed rgba(16, 185, 129, 0.4);
    letter-spacing: -0.02em;
  }
  /* Badges */
  .badge { display: inline-block; padding: 0.35rem 0.75rem; border-radius: 999px; font-size: 0.8rem; font-weight: 600; }
  .badge-low { background: #d1fae5; color: #047857; }
  .badge-med { background: #fef3c7; color: #b45309; }
  .badge-high { background: #fee2e2; color: #b91c1c; }
  /* Metric row */
  .metric-row { display: flex; justify-content: space-between; align-items: center; padding: 0.6rem 0; border-bottom: 1px solid rgba(0,0,0,0.06); font-size: 0.9rem; }
  .metric-row:last-child { border-bottom: none; }
  .metric-name { color: #64748b; font-weight: 500; }
  .metric-value { font-weight: 700; color: #0f172a; }
  /* Insights strip */
  .insight-box {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.08) 0%, rgba(5, 150, 105, 0.05) 100%);
    border-radius: 12px;
    padding: 1rem 1.25rem;
    border-left: 4px solid #10b981;
    margin-bottom: 0.75rem;
    font-size: 0.9rem;
    color: #334155;
  }
  .insight-box strong { color: #0f172a; }
  /* Header bar */
  .top-bar {
    background: rgba(255,255,255,0.9);
    backdrop-filter: blur(10px);
    border-radius: 16px;
    padding: 1rem 1.5rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 2px 12px rgba(0,0,0,0.04);
    border: 1px solid rgba(255,255,255,0.8);
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1rem;
  }
  .top-bar h1 { margin: 0; font-size: 1.35rem; font-weight: 800; color: #0f172a; letter-spacing: -0.03em; }
  .pill {
    display: inline-flex; align-items: center; gap: 0.5rem;
    padding: 0.35rem 0.7rem; border-radius: 999px;
    font-size: 0.78rem; font-weight: 700;
    border: 1px solid rgba(0,0,0,0.06);
    background: rgba(255,255,255,0.7);
    color: #0f172a;
  }
  .pill.live { background: rgba(16,185,129,0.12); border-color: rgba(16,185,129,0.25); color: #047857; }
  .pill.offline { background: rgba(100,116,139,0.10); border-color: rgba(100,116,139,0.25); color: #334155; }
  /* Tabs styling override */
  .stTabs [data-baseweb="tab-list"] { gap: 0.5rem; }
  .stTabs [data-baseweb="tab"] { 
    border-radius: 10px; padding: 0.6rem 1.2rem; font-weight: 600;
    background: rgba(255,255,255,0.6); color: #64748b;
  }
  .stTabs [aria-selected="true"] { background: #10b981 !important; color: #fff !important; }
  /* Sidebar expand/collapse icon tilt */
  [data-testid="collapsedControl"] [data-testid="stIconMaterial"],
  [data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"] {
    transform: rotate(12deg);
  }
  /* Hide streamlit branding for cleaner look */
  #MainMenu { visibility: hidden; }
  footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


def run_recommendations_and_store(
    location: str,
    crop: str,
    growth_stage: str,
    soil_type: str,
    water_availability: str,
    seed: int = 42,
) -> Optional[Dict[str, Any]]:
    """Run pipeline and store result in session_state."""
    try:
        validate_inputs(crop, growth_stage, soil_type, water_availability)
    except ValueError as e:
        st.error(str(e))
        return None
    with st.spinner("Generating your farm plan…"):
        forecast = get_weather_forecast(location, days=7, seed=seed)
        if not forecast:
            st.error("No weather data.")
            return None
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
    st.session_state["recommendations"] = recommendations
    st.session_state["forecast"] = forecast
    st.session_state["location"] = location
    st.session_state["crop"] = crop
    st.session_state["growth_stage"] = growth_stage
    st.session_state["soil_type"] = soil_type
    st.session_state["water_availability"] = water_availability
    st.session_state["last_updated"] = datetime.now().strftime("%d %b %Y, %H:%M")
    plan_path = os.path.join(os.getcwd(), PLAN_FILENAME)
    save_plan(
        plan_path, location, crop, growth_stage, soil_type, water_availability,
        recommendations, forecast,
    )
    return recommendations


def build_smart_insights(rec: Dict[str, Any], forecast: List[Dict[str, Any]]) -> List[str]:
    """Generate short insight bullets from recommendations."""
    insights = []
    irr = rec["irrigation_plan"]
    skip_days = [r["date"] for r in irr if r.get("action") == "SKIP"]
    if skip_days:
        insights.append(f"Rain predicted on {len(skip_days)} day(s) – irrigation skipped for those days. Save water by relying on rainfall.")
    total_water = sum(r.get("liters_per_acre", 0) for r in irr)
    if total_water > 20000:
        insights.append(f"7-day irrigation total: {total_water:,} L/acre. Consider soil moisture checks to avoid over-irrigation.")
    else:
        insights.append(f"7-day irrigation total: {total_water:,} L/acre. Stay on schedule for best yield.")
    risk = rec["pest_advice"]["risk_level"]
    if risk == "HIGH":
        insights.append("Pest risk is HIGH – daily scouting and ready-to-use interventions are recommended.")
    elif risk == "MEDIUM":
        insights.append("Pest risk is MEDIUM – scout every 3–4 days and use threshold-based sprays.")
    else:
        insights.append("Pest risk is LOW – maintain field hygiene and weekly scouting.")
    y_low, y_high = rec["yield_low"], rec["yield_high"]
    insights.append(f"Expected yield range: {y_low:.1f}–{y_high:.1f} quintals/acre. Actual yield depends on field conditions and inputs.")
    return insights


# ----- Sidebar -----
with st.sidebar:
    st.markdown("## 🌾 KrishiCopilot")
    st.caption("AI Smart Farming Advisor")
    st.markdown("---")
    st.markdown("**📍 Farm setup**")
    location = st.text_input("Location", value=DEFAULT_LOCATION, placeholder="e.g. Warangal, Telangana")
    if not location:
        location = DEFAULT_LOCATION
    crop = st.selectbox("Crop", ALLOWED_CROPS, index=ALLOWED_CROPS.index(DEFAULT_CROP))
    growth_stage = st.selectbox("Growth stage", ALLOWED_STAGES, index=ALLOWED_STAGES.index(DEFAULT_STAGE))
    soil_type = st.selectbox("Soil type", ALLOWED_SOILS, index=ALLOWED_SOILS.index(DEFAULT_SOIL))
    water_availability = st.selectbox("Water availability", ALLOWED_WATER, index=ALLOWED_WATER.index(DEFAULT_WATER))
    use_api = bool(os.environ.get("OPENWEATHER_API_KEY", "").strip())
    st.markdown(
        f'<span class="pill {"live" if use_api else "offline"}">🌤️ {"Live weather" if use_api else "Offline weather"}</span>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    run_btn = st.button("✨ Get recommendations", type="primary", use_container_width=True)
    st.markdown("---")
    st.caption("Change inputs and click again to compare scenarios.")

if run_btn:
    rec = run_recommendations_and_store(
        location, crop, growth_stage, soil_type, water_availability, seed=42
    )
    if rec:
        st.success("Dashboard updated!")
        st.rerun()

# ----- Main -----
rec: Optional[Dict[str, Any]] = st.session_state.get("recommendations")
forecast: Optional[List[Dict[str, Any]]] = st.session_state.get("forecast")
loc = st.session_state.get("location", location)
crop_name = st.session_state.get("crop", crop)
last_updated = st.session_state.get("last_updated", "")

# Header
c1, c2, c3 = st.columns([2, 2, 1])
with c1:
    st.markdown(f"### Welcome back — *{crop_name.title()}* at *{st.session_state.get('growth_stage', growth_stage)}*")
with c2:
    st.text_input("Search", placeholder="Search recommendations…", key="header_search", label_visibility="collapsed")
with c3:
    if last_updated:
        st.caption(f"Updated {last_updated}")
    st.markdown("🔔 👤 **Farmer**")

if rec and forecast:
    irr_plan = rec["irrigation_plan"]
    active_tasks = sum(1 for r in irr_plan if r.get("action") != "SKIP")
    pest_level = rec["pest_advice"]["risk_level"]
    yield_mid = (rec["yield_low"] + rec["yield_high"]) / 2
    avg_temp = sum(d.get("temp_max", 0) for d in forecast) / len(forecast) if forecast else 0
    total_water = sum(r.get("liters_per_acre", 0) for r in irr_plan)
    badge_class = "badge-low" if pest_level == "LOW" else ("badge-high" if pest_level == "HIGH" else "badge-med")
    days = [d.get("date", "")[-2:] for d in forecast]

    # Tabs
    tab_overview, tab_weather, tab_irrigation, tab_pest, tab_vision, tab_plan = st.tabs([
        "📊 Overview",
        "🌤️ Weather",
        "💧 Irrigation",
        "🛡️ Pest & Fertilizer",
        "📷 Crop Vision",
        "📄 Plan & Export",
    ])

    with tab_overview:
        # KPI row
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(f'<div class="kpi-modern"><div class="val">{crop_name.title()}</div><div class="lbl">Active crop</div><div class="sub">1 field</div></div>', unsafe_allow_html=True)
        with k2:
            st.markdown(f'<div class="kpi-modern"><div class="val">{active_tasks}</div><div class="lbl">Irrigation days</div><div class="sub">of 7 days</div></div>', unsafe_allow_html=True)
        with k3:
            st.markdown(f'<div class="kpi-modern"><div class="val">{pest_level}</div><div class="lbl">Pest risk</div><div class="sub"><span class="badge {badge_class}">{pest_level}</span></div></div>', unsafe_allow_html=True)
        with k4:
            st.markdown(f'<div class="kpi-modern"><div class="val">{yield_mid:.0f} q/ac</div><div class="lbl">Expected yield</div><div class="sub">{rec["yield_low"]:.1f}–{rec["yield_high"]:.1f} range</div></div>', unsafe_allow_html=True)

        # Smart insights
        st.markdown("**💡 Smart insights**")
        insights = build_smart_insights(rec, forecast)
        for tip in insights:
            st.markdown(f'<div class="insight-box"><strong>Tip:</strong> {tip}</div>', unsafe_allow_html=True)
        st.caption("Change location, crop, or water availability in the sidebar and run again to compare scenarios.")

        # Two columns: map + performance
        col_left, col_right = st.columns([3, 2])
        with col_left:
            st.markdown('<div class="hero-map">📍 Field map — ' + loc + '</div>', unsafe_allow_html=True)
            st.markdown("**7-day weather**")
            weather_df = pd.DataFrame(forecast)[["date", "temp_min", "temp_max", "rain_mm", "description"]]
            weather_df.columns = ["Date", "Min °C", "Max °C", "Rain (mm)", "Condition"]
            st.dataframe(weather_df, use_container_width=True, hide_index=True)
        with col_right:
            risk_to_pct = {"LOW": 85, "MEDIUM": 55, "HIGH": 25}
            perf_pct = risk_to_pct.get(pest_level, 50)
            if HAS_PLOTLY:
                fig_donut = go.Figure(data=[go.Pie(
                    values=[perf_pct, 100 - perf_pct],
                    hole=0.72,
                    marker_colors=["#10b981", "#e2e8f0"],
                    showlegend=False,
                    textinfo="none",
                )])
                fig_donut.update_layout(
                    annotations=[dict(text=f"{perf_pct}%", x=0.5, y=0.5, font_size=28, showarrow=False, font_family="Plus Jakarta Sans")],
                    margin=dict(t=10, b=10, l=10, r=10),
                    height=200,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.markdown("**Performance score**")
                st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": False})
            else:
                st.metric("Performance score", f"{perf_pct}%")
            st.markdown("**Metrics**")
            metrics_html = f"""
            <div class="glass-card">
              <div class="metric-row"><span class="metric-name">Yield range</span><span class="metric-value">{rec['yield_low']:.1f}–{rec['yield_high']:.1f} q/ac</span></div>
              <div class="metric-row"><span class="metric-name">Water (7-day)</span><span class="metric-value">{total_water:,} L</span></div>
              <div class="metric-row"><span class="metric-name">Pest risk</span><span class="badge {badge_class}">{pest_level}</span></div>
              <div class="metric-row"><span class="metric-name">Soil</span><span class="metric-value">{st.session_state.get('soil_type', '—')}</span></div>
              <div class="metric-row"><span class="metric-name">Avg temp</span><span class="metric-value">{avg_temp:.0f}°C</span></div>
            </div>
            """
            st.markdown(metrics_html, unsafe_allow_html=True)

        # Charts row
        st.markdown("**Trends**")
        yield_trend = [yield_mid * (0.1 + 0.15 * i) for i in range(7)]
        yield_trend[-1] = yield_mid
        if HAS_PLOTLY:
            fig_line = go.Figure(data=[go.Scatter(x=days, y=yield_trend, mode="lines+markers", line=dict(color="#10b981", width=2.5), marker=dict(size=10))])
            fig_line.update_layout(margin=dict(t=20, b=30), height=220, xaxis_title="Day", yaxis_title="Yield (q/ac)", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_family="Plus Jakarta Sans")
            st.plotly_chart(fig_line, use_container_width=True, config={"displayModeBar": False})
        c1, c2 = st.columns(2)
        with c1:
            if HAS_PLOTLY:
                fig_bar = go.Figure(data=[go.Bar(x=days, y=[r.get("liters_per_acre", 0) for r in irr_plan], marker_color="#10b981")])
                fig_bar.update_layout(title="Irrigation (L/acre) by day", margin=dict(t=30, b=30), height=220, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})
        with c2:
            st.markdown("**Recent activity**")
            for r in irr_plan[:4]:
                action, dt = r.get("action", ""), r.get("date", "")
                if action == "SKIP":
                    st.markdown(f"- ☔ **{dt}** — Irrigation skipped (rain)")
                else:
                    st.markdown(f"- 💧 **{dt}** — {action} irrigation")
            summary_short = rec["pest_advice"]["summary"][:55] + ("…" if len(rec["pest_advice"]["summary"]) > 55 else "")
            st.markdown(f"- 🌾 **Pest** — {pest_level}: {summary_short}")

    with tab_weather:
        st.markdown("**7-day weather forecast**")
        weather_df = pd.DataFrame(forecast)
        weather_df["Temp range"] = weather_df.apply(lambda r: f"{r['temp_min']:.0f}–{r['temp_max']:.0f} °C", axis=1)
        st.dataframe(
            weather_df[["date", "Temp range", "humidity_avg", "rain_mm", "description"]].rename(columns={"date": "Date", "humidity_avg": "Humidity %", "rain_mm": "Rain (mm)", "description": "Condition"}),
            use_container_width=True,
            hide_index=True,
        )
        if HAS_PLOTLY:
            fig_temp = go.Figure()
            fig_temp.add_trace(go.Scatter(x=[d["date"] for d in forecast], y=[d["temp_max"] for d in forecast], name="Max °C", line=dict(color="#f59e0b", width=2)))
            fig_temp.add_trace(go.Scatter(x=[d["date"] for d in forecast], y=[d["temp_min"] for d in forecast], name="Min °C", line=dict(color="#3b82f6", width=2)))
            fig_temp.update_layout(title="Temperature trend", height=280, margin=dict(t=40), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_temp, use_container_width=True, config={"displayModeBar": False})
            fig_rain = go.Figure(data=[go.Bar(x=[d["date"] for d in forecast], y=[d["rain_mm"] for d in forecast], marker_color="#10b981")])
            fig_rain.update_layout(title="Rain (mm) by day", height=260, margin=dict(t=40), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_rain, use_container_width=True, config={"displayModeBar": False})

    with tab_irrigation:
        st.markdown("**7-day irrigation schedule**")
        irr_df = pd.DataFrame(irr_plan)
        irr_df = irr_df.rename(columns={"date": "Date", "action": "Action", "rain_mm": "Rain (mm)", "liters_per_acre": "L/acre", "note": "Note"})
        st.dataframe(irr_df, use_container_width=True, hide_index=True)
        if HAS_PLOTLY:
            fig_irr = go.Figure(data=[go.Bar(x=days, y=[r.get("liters_per_acre", 0) for r in irr_plan], marker_color="#10b981", text=[r.get("action", "") for r in irr_plan], textposition="outside")])
            fig_irr.update_layout(title="L/acre by day", height=300, margin=dict(t=40), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_irr, use_container_width=True, config={"displayModeBar": False})
        st.info(f"**Total 7-day water:** {total_water:,} L/acre. Days with rain ≥ 8 mm are skipped.")

    with tab_pest:
        pest = rec["pest_advice"]
        st.markdown(f"**Pest risk:** ")
        st.markdown(f'<span class="badge {badge_class}">{pest_level}</span>', unsafe_allow_html=True)
        st.markdown("")
        st.markdown(pest["summary"])
        st.markdown("**Likely pests:** " + ", ".join(pest["likely_pests"]))
        st.markdown("**Prevention:** " + pest["prevention_steps"])
        st.markdown("---")
        st.markdown("**Fertilizer recommendation**")
        st.text_area("", value=rec["fertilizer"], height=140, disabled=True, key="fert_tab", label_visibility="collapsed")

    with tab_vision:
        st.markdown("**Crop Vision (camera / image upload)**")
        st.caption("Upload a crop/leaf photo or take one with your camera to get quick AI labels. For best results, use a clear, close photo in good light.")

        left, right = st.columns([3, 2])
        with left:
            src = st.radio("Input source", ["Upload image", "Use camera"], horizontal=True)
            uploaded = None
            if src == "Upload image":
                uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "webp"])
            else:
                uploaded = st.camera_input("Take a photo")

            if uploaded is None:
                st.info("Add an image to run crop detection.")
            else:
                img = Image.open(uploaded).convert("RGB")
                st.image(img, caption="Input image", use_container_width=True)

                model = st.selectbox(
                    "Detection model",
                    [
                        "google/vit-base-patch16-224 (general)",
                    ],
                    index=0,
                )
                run = st.button("🔎 Detect crop / plant", type="primary", use_container_width=True)
                if run:
                    with st.spinner("Analyzing image…"):
                        preds, err = analyze_image_with_hf(uploaded.getvalue(), model=model.split(" ")[0])
                    if err:
                        st.warning(err)
                        st.caption("Tip: set `HF_API_TOKEN` env var to enable detection, or keep using the rest of the app offline.")
                    else:
                        st.success("Detection complete")
                        topk = preds[:5] if preds else []
                        if not topk:
                            st.warning("No predictions returned.")
                        else:
                            for p in topk:
                                st.progress(min(max(float(p["score"]), 0.0), 1.0), text=f'{p["label"]} — {p["score"]:.2%}')

        with right:
            st.markdown("**What you can do next**")
            st.markdown(
                """
                <div class="glass-card">
                  <div class="metric-row"><span class="metric-name">Save image</span><span class="metric-value">Export for records</span></div>
                  <div class="metric-row"><span class="metric-name">Attach notes</span><span class="metric-value">Track issues</span></div>
                  <div class="metric-row"><span class="metric-name">Compare</span><span class="metric-value">Before/after</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption("Next upgrade: plant disease-specific model + localized remedies (works best with a curated dataset).")
    with tab_plan:
        plan_text = format_plan_text(
            loc, crop_name, st.session_state.get("growth_stage", ""), st.session_state.get("soil_type", ""),
            st.session_state.get("water_availability", ""), rec, forecast,
        )
        st.download_button("📥 Download weekly plan (plan.txt)", data=plan_text, file_name="plan.txt", mime="text/plain", type="primary")
        st.markdown("")
        with st.expander("View full plan text"):
            st.code(plan_text, language=None)
else:
    st.markdown("### 👋 Get started")
    st.markdown("Set your **location**, **crop**, **growth stage**, **soil type**, and **water availability** in the sidebar, then click **Get recommendations** to build your dashboard.")
    st.markdown("")
    st.markdown('<div class="glass-card"><strong>Tip:</strong> You can run multiple times with different inputs (e.g. change water availability) to compare how recommendations change.</div>', unsafe_allow_html=True)
    st.info("👈 Open the sidebar and click **✨ Get recommendations** to load your farm dashboard.")
[]
