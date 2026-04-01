"""
app.py — AI-Based Personalized Nutrition Advisor  (v2 — Profile-Aware)

Pages:
  1. Log My Meals  (profile setup + daily meal logging)
  2. My Nutrition Report  (personalized targets, AI prediction, disease tips)
  3. About
"""

import os
import datetime
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from nutrition_db import get_food_names, get_food_info
from weight_advisor import (
    GOAL_LOSE, GOAL_GAIN, GOAL_MAINTAIN,
    DIET_PREFERENCES,
    get_weight_goal_recommendation,
    compute_weight_plan,
    get_weekly_meal_plan,
    get_goal_foods,
    get_safety_guidelines,
    get_weekly_tips,
    filter_meal_items,
)
from recommender import (
    ACTIVITY_LEVELS,
    compute_personalized_targets,
    compute_bmi,
    bmi_category,
    predict_nutrition_status,
    get_recommendations,
    get_disease_tips,
)

# ── Constants ──────────────────────────────────────────────────────────────────
LOG_PATH        = os.path.join("data", "user_logs.csv")
PROFILE_PATH    = os.path.join("data", "user_profiles.csv")
WEIGHT_LOG_PATH = os.path.join("data", "weight_logs.csv")
LOG_COLUMNS     = ["user", "date", "meal_type", "food_item", "quantity_g"]
PROFILE_COLUMNS = ["user", "age", "gender", "weight_kg", "height_cm",
                   "diseases", "activity_level", "diet_preference"]
WEIGHT_LOG_COLUMNS = ["user", "date", "weight_kg"]

MEAL_TYPES    = ["Breakfast", "Lunch", "Dinner", "Snack"]
GENDERS       = ["Male", "Female", "Other / Prefer not to say"]
DISEASES_LIST = [
    "Diabetes", "Hypertension", "Anemia", "Obesity", "PCOS",
    "Osteoporosis", "Thyroid Issues", "Lactose Intolerant", "Celiac Disease",
]

NUTRIENT_LABELS = {
    "protein_g":    "Protein (g)",
    "iron_mg":      "Iron (mg)",
    "vitamin_c_mg": "Vitamin C (mg)",
    "fiber_g":      "Fiber (g)",
    "calories":     "Calories (kcal)",
    "carbs_g":      "Carbs (g)",
    "fat_g":        "Fat (g)",
}

DISEASE_COLORS = {
    "Diabetes":          "#FF9F43",
    "Hypertension":      "#EE5A24",
    "Anemia":            "#E84393",
    "Obesity":           "#A29BFE",
    "PCOS":              "#FD79A8",
    "Osteoporosis":      "#74B9FF",
    "Thyroid Issues":    "#55EFC4",
    "Lactose Intolerant":"#FDCB6E",
    "Celiac Disease":    "#6C5CE7",
}

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NutriAI Advisor",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Outfit:wght@400;600;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0F0F1A;
    color: #E8E8F0;
  }

  /* ── Sidebar ─────────────────────────────────────────── */
  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #13132b 0%, #1a1a3e 100%);
    border-right: 1px solid rgba(108,99,255,0.25);
  }
  [data-testid="stSidebar"] .stRadio label { color: #E8E8F0 !important; font-size: 1rem !important; }

  /* ── Main area ───────────────────────────────────────── */
  .main .block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 1150px; }

  /* ── Hero banner ─────────────────────────────────────── */
  .hero-banner {
    background: linear-gradient(135deg, #6C63FF 0%, #3d5afe 50%, #FF6584 100%);
    border-radius: 20px; padding: 2.2rem 2rem; margin-bottom: 1.8rem;
    text-align: center; animation: fadeSlide 0.6s ease;
  }
  .hero-banner h1 { font-family:'Outfit',sans-serif; font-size:2.4rem; font-weight:700; color:#fff; margin:0; }
  .hero-banner p  { color:rgba(255,255,255,0.85); font-size:1rem; margin-top:0.4rem; }

  /* ── Profile card ────────────────────────────────────── */
  .profile-card {
    background: linear-gradient(135deg, #1a1a2e, #16213e);
    border: 1px solid rgba(108,99,255,0.4);
    border-radius: 16px; padding: 1.2rem 1.6rem; margin-bottom: 1.2rem;
    animation: fadeSlide 0.45s ease;
  }

  /* ── Metric card ─────────────────────────────────────── */
  .metric-card {
    background: linear-gradient(135deg, #1a1a2e, #16213e);
    border: 1px solid rgba(108,99,255,0.3);
    border-radius: 16px; padding: 1.1rem 1.2rem;
    text-align: center; transition: transform 0.25s, box-shadow 0.25s;
    animation: fadeSlide 0.5s ease; margin-bottom: 8px;
  }
  .metric-card:hover { transform: translateY(-4px); box-shadow: 0 8px 30px rgba(108,99,255,0.35); }
  .metric-card .label { font-size:0.72rem; color:#9999cc; text-transform:uppercase; letter-spacing:1px; }
  .metric-card .value { font-size:1.75rem; font-weight:700; color:#6C63FF; }
  .metric-card .unit  { font-size:0.72rem; color:#7777aa; }

  /* ── Status badge ────────────────────────────────────── */
  .status-badge {
    display:inline-block; border-radius:50px; padding:0.45rem 1.4rem;
    font-weight:700; font-size:1.05rem; letter-spacing:0.5px;
  }
  .status-balanced  { background:rgba(67,233,123,0.18); color:#43E97B; border:1px solid #43E97B; }
  .status-deficient { background:rgba(255,101,132,0.18); color:#FF6584; border:1px solid #FF6584; }

  /* ── Food card ───────────────────────────────────────── */
  .food-card {
    background:#1A1A2E; border:1px solid rgba(108,99,255,0.2);
    border-radius:14px; padding:0.9rem 1.1rem; margin:0.4rem 0;
    transition: transform 0.2s;
  }
  .food-card:hover { transform:translateX(6px); border-color:#6C63FF; }
  .food-card .food-name   { font-weight:600; font-size:0.95rem; color:#6C63FF; }
  .food-card .food-reason { font-size:0.82rem; color:#aaaacc; margin-top:3px; }

  /* ── Tip / disease tip item ──────────────────────────── */
  .tip-item {
    background:rgba(108,99,255,0.08); border-left:3px solid #6C63FF;
    border-radius:8px; padding:0.5rem 1rem; margin:0.3rem 0;
    font-size:0.88rem; color:#c8c8e8;
  }
  .disease-tip-item {
    background:rgba(255,159,67,0.08); border-radius:8px;
    padding:0.5rem 1rem; margin:0.3rem 0; font-size:0.88rem; color:#e8dfc8;
  }

  /* ── Disease section card ────────────────────────────── */
  .disease-card {
    border-radius:16px; padding:1.2rem 1.5rem; margin:0.8rem 0;
    border:1px solid rgba(255,255,255,0.1);
  }
  .disease-card h4 { margin:0 0 0.6rem 0; font-size:0.95rem; font-weight:700; }

  /* ── BMI badge ───────────────────────────────────────── */
  .bmi-badge {
    display:inline-block; border-radius:50px; padding:0.3rem 1rem;
    font-weight:700; font-size:0.85rem; margin-left:8px;
  }
  .bmi-normal      { background:rgba(67,233,123,0.18); color:#43E97B; }
  .bmi-underweight { background:rgba(74,114,255,0.18); color:#74B9FF; }
  .bmi-overweight  { background:rgba(253,203,110,0.2); color:#FDCB6E; }
  .bmi-obese       { background:rgba(255,101,132,0.18); color:#FF6584; }

  /* ── Section header ──────────────────────────────────── */
  .section-header {
    font-family:'Outfit',sans-serif; font-size:1.4rem; font-weight:700; color:#6C63FF;
    border-bottom:2px solid rgba(108,99,255,0.3);
    padding-bottom:0.35rem; margin:1.3rem 0 0.9rem 0;
  }

  /* ── About card ──────────────────────────────────────── */
  .about-card {
    background:#1A1A2E; border:1px solid rgba(108,99,255,0.25);
    border-radius:18px; padding:1.6rem 1.8rem; margin:0.8rem 0;
  }
  .about-card h3 { color:#6C63FF; margin-top:0; font-family:'Outfit',sans-serif; }

  /* ── Form fields ─────────────────────────────────────── */
  input[type="text"], .stTextInput input {
    background:#16213E !important; color:#E8E8F0 !important;
    border:1px solid rgba(108,99,255,0.35) !important; border-radius:10px !important;
  }
  .stSelectbox > div > div {
    background:#16213E !important; border:1px solid rgba(108,99,255,0.35) !important;
    border-radius:10px !important; color:#E8E8F0 !important;
  }
  .stNumberInput input {
    background:#16213E !important; color:#E8E8F0 !important;
    border:1px solid rgba(108,99,255,0.35) !important; border-radius:10px !important;
  }
  .stMultiSelect > div { background:#16213E !important; border-radius:10px !important; }

  /* ── Buttons ─────────────────────────────────────────── */
  .stButton > button {
    background:linear-gradient(135deg,#6C63FF,#3d5afe) !important;
    color:#fff !important; border:none !important; border-radius:12px !important;
    font-weight:600 !important; font-size:0.92rem !important;
    padding:0.5rem 1.6rem !important; transition:all 0.3s !important; width:100%;
  }
  .stButton > button:hover {
    box-shadow:0 6px 24px rgba(108,99,255,0.55) !important;
    transform:translateY(-2px) !important;
  }

  /* ── Misc ────────────────────────────────────────────── */
  hr { border-color:rgba(108,99,255,0.2) !important; }
  .stAlert { border-radius:12px !important; }
  .stSpinner > div { border-top-color:#6C63FF !important; }
  .stDataFrame { background:#1a1a2e !important; border-radius:12px !important; }
  .stTabs [data-baseweb="tab"]        { color:#9999cc; }
  .stTabs [aria-selected="true"]      { color:#6C63FF; font-weight:700; }

  @keyframes fadeSlide {
    from { opacity:0; transform:translateY(10px); }
    to   { opacity:1; transform:translateY(0); }
  }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Helper — I/O utilities
# ══════════════════════════════════════════════════════════════════════════════

def ensure_log_file():
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(LOG_PATH):
        pd.DataFrame(columns=LOG_COLUMNS).to_csv(LOG_PATH, index=False)


def ensure_profile_file():
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(PROFILE_PATH):
        pd.DataFrame(columns=PROFILE_COLUMNS).to_csv(PROFILE_PATH, index=False)


def load_logs() -> pd.DataFrame:
    ensure_log_file()
    return pd.read_csv(LOG_PATH, parse_dates=["date"])


def save_log_entry(user, date, meal_type, food_item, quantity_g):
    ensure_log_file()
    row = pd.DataFrame([{
        "user": user, "date": date, "meal_type": meal_type,
        "food_item": food_item, "quantity_g": quantity_g,
    }])
    row.to_csv(LOG_PATH, mode="a", header=False, index=False)


def save_profile(profile_dict: dict):
    """Upsert a user profile row in user_profiles.csv."""
    ensure_profile_file()
    df = pd.read_csv(PROFILE_PATH)
    # Convert diseases list to pipe-separated string for storage
    d = dict(profile_dict)
    if isinstance(d.get("diseases"), list):
        d["diseases"] = "|".join(d["diseases"]) if d["diseases"] else ""
    user = d["user"]
    df = df[df["user"] != user]           # remove old entry
    df = pd.concat([df, pd.DataFrame([d])], ignore_index=True)
    df.to_csv(PROFILE_PATH, index=False)


def load_profile(user: str) -> dict | None:
    """Return profile dict for given user, or None if not found."""
    ensure_profile_file()
    df = pd.read_csv(PROFILE_PATH)
    row = df[df["user"] == user]
    if row.empty:
        return None
    r = row.iloc[0].to_dict()
    # Parse diseases back to list
    raw = str(r.get("diseases", ""))
    r["diseases"] = [d for d in raw.split("|") if d] if raw else []
    return r


# ══════════════════════════════════════════════════════════════════════════════
# Helper — Nutrition computation
# ══════════════════════════════════════════════════════════════════════════════

def compute_nutrient_intake(row: pd.Series) -> dict:
    info  = get_food_info(row["food_item"])
    scale = row["quantity_g"] / 100.0
    return {k: v * scale for k, v in info.items() if k != "food_name"}


def get_weekly_averages(user: str) -> tuple[pd.DataFrame, dict]:
    """Returns (daily_df, weekly_avg_dict) for last 7 days."""
    logs  = load_logs()
    today = pd.Timestamp.today().normalize()
    cutoff = today - pd.Timedelta(days=6)
    user_logs = logs[
        (logs["user"] == user) &
        (pd.to_datetime(logs["date"]) >= cutoff)
    ].copy()

    if user_logs.empty:
        return pd.DataFrame(), {}

    nutrient_rows = []
    for _, row in user_logs.iterrows():
        n = compute_nutrient_intake(row)
        n["date"] = pd.to_datetime(row["date"]).normalize()
        nutrient_rows.append(n)

    nutrient_df = pd.DataFrame(nutrient_rows)
    daily_df    = nutrient_df.groupby("date").sum(numeric_only=True).reset_index()
    weekly_avg  = daily_df[[c for c in daily_df.columns if c != "date"]].mean().to_dict()
    return daily_df, weekly_avg


# ══════════════════════════════════════════════════════════════════════════════
# Helper — Charts
# ══════════════════════════════════════════════════════════════════════════════

def make_bar_chart(weekly_avg: dict, targets: dict) -> go.Figure:
    """Horizontal bar chart: intake vs personalized targets."""
    nutrients = ["protein_g", "iron_mg", "vitamin_c_mg", "fiber_g"]
    labels    = [NUTRIENT_LABELS[n] for n in nutrients]
    intake    = [round(weekly_avg.get(n, 0), 2) for n in nutrients]
    rdv       = [targets.get(n, 1) for n in nutrients]
    pct       = [min((i / r * 100) if r else 0, 150) for i, r in zip(intake, rdv)]
    colors    = ["#43E97B" if p >= 100 else "#FF6584" for p in pct]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Your Intake", x=intake, y=labels, orientation="h",
        marker=dict(color=colors, opacity=0.9),
        text=[f"{v:.1f}" for v in intake],
        textposition="outside", textfont=dict(color="#E8E8F0", size=12),
    ))
    fig.add_trace(go.Bar(
        name="Your Target", x=rdv, y=labels, orientation="h",
        marker=dict(color="rgba(108,99,255,0.25)"),
        text=[f"Target: {v}" for v in rdv],
        textposition="outside", textfont=dict(color="#7777aa", size=11),
    ))
    fig.update_layout(
        barmode="overlay",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E8E8F0", family="Inter"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="rgba(108,99,255,0.1)", zerolinecolor="rgba(108,99,255,0.2)"),
        yaxis=dict(gridcolor="rgba(108,99,255,0.05)"),
        margin=dict(l=10, r=90, t=30, b=20), height=300,
    )
    return fig


def make_calories_line(daily_df: pd.DataFrame, calorie_target: float) -> go.Figure:
    fig = px.line(
        daily_df, x="date", y="calories", markers=True,
        labels={"calories": "Calories (kcal)", "date": "Date"},
    )
    fig.add_hline(
        y=calorie_target, line_dash="dot", line_color="#FF6584", opacity=0.7,
        annotation_text=f"Target: {calorie_target:.0f} kcal",
        annotation_font_color="#FF6584",
    )
    fig.update_traces(line=dict(color="#6C63FF", width=3), marker=dict(size=8, color="#43E97B"))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E8E8F0", family="Inter"),
        xaxis=dict(gridcolor="rgba(108,99,255,0.1)", tickformat="%d %b"),
        yaxis=dict(gridcolor="rgba(108,99,255,0.1)"),
        margin=dict(l=10, r=20, t=20, b=20), height=280,
    )
    return fig


def make_macros_pie(weekly_avg: dict) -> go.Figure:
    """Macro-nutrient distribution pie chart."""
    labels = ["Carbs", "Protein", "Fat"]
    cals   = [
        weekly_avg.get("carbs_g", 0)   * 4,
        weekly_avg.get("protein_g", 0) * 4,
        weekly_avg.get("fat_g", 0)     * 9,
    ]
    fig = go.Figure(go.Pie(
        labels=labels, values=cals,
        marker=dict(colors=["#6C63FF", "#43E97B", "#FF6584"]),
        hole=0.55, textinfo="label+percent",
        textfont=dict(color="#E8E8F0", size=12),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E8E8F0", family="Inter"),
        showlegend=False,
        margin=dict(l=10, r=10, t=30, b=10), height=260,
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# Helper — Misc UI
# ══════════════════════════════════════════════════════════════════════════════

def status_class(label: str) -> str:
    return "status-balanced" if label == "balanced" else "status-deficient"


def bmi_badge_class(cat: str) -> str:
    mapping = {
        "Normal Weight": "bmi-normal",
        "Underweight":   "bmi-underweight",
        "Overweight":    "bmi-overweight",
        "Obese":         "bmi-obese",
    }
    return mapping.get(cat, "bmi-normal")


# ══════════════════════════════════════════════════════════════════════════════
# Helper — Weight log I/O & chart  (used by Weight Plan page)
# ══════════════════════════════════════════════════════════════════════════════

def ensure_weight_log():
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(WEIGHT_LOG_PATH):
        pd.DataFrame(columns=WEIGHT_LOG_COLUMNS).to_csv(WEIGHT_LOG_PATH, index=False)

def load_weight_logs(user: str) -> pd.DataFrame:
    ensure_weight_log()
    df = pd.read_csv(WEIGHT_LOG_PATH, parse_dates=["date"])
    return df[df["user"] == user].sort_values("date").reset_index(drop=True)

def save_weight_log(user: str, date, weight_kg: float):
    ensure_weight_log()
    df = pd.read_csv(WEIGHT_LOG_PATH, parse_dates=["date"])
    df = df[~((df["user"] == user) & (pd.to_datetime(df["date"]).dt.date == pd.to_datetime(date).date()))]
    row = pd.DataFrame([{"user": user, "date": date, "weight_kg": weight_kg}])
    pd.concat([df, row], ignore_index=True).to_csv(WEIGHT_LOG_PATH, index=False)

def make_weight_chart(wlogs: pd.DataFrame, start_w: float, target_w: float, goal: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=wlogs["date"], y=wlogs["weight_kg"],
        mode="lines+markers", name="Your Weight",
        line=dict(color="#6C63FF", width=3),
        marker=dict(size=9, color="#43E97B"),
    ))
    if len(wlogs) >= 2:
        x0, x1 = wlogs["date"].iloc[0], wlogs["date"].iloc[-1]
        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[start_w, target_w],
            mode="lines", name="Goal Trajectory",
            line=dict(color="#FF6584", dash="dot", width=2),
        ))
    fig.add_hline(y=target_w, line_dash="dot", line_color="#FF6584", opacity=0.5,
                  annotation_text=f"Target: {target_w} kg",
                  annotation_font_color="#FF6584")
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E8E8F0", family="Inter"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1,
                    bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="rgba(108,99,255,0.1)", tickformat="%d %b"),
        yaxis=dict(gridcolor="rgba(108,99,255,0.1)", title="Weight (kg)"),
        margin=dict(l=10, r=20, t=20, b=20), height=300,
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar navigation
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:1rem 0 1.5rem 0;'>
      <div style='font-size:3rem;'>🥗</div>
      <div style='font-family:Outfit,sans-serif; font-size:1.25rem; font-weight:700;
                  background:linear-gradient(135deg,#6C63FF,#FF6584);
                  -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
        NutriAI Advisor
      </div>
      <div style='font-size:0.72rem; color:#7777aa; margin-top:4px;'>
        Powered by Random Forest ML
      </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        ["📋  Log My Meals", "📊  My Nutrition Report",
         "⚖️  Weight Plan", "ℹ️  About"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.78rem; color:#555577; padding:0.5rem 0;'>
      <b style='color:#6C63FF;'>How to use:</b><br>
      1. Set up your health profile<br>
      2. Log your daily meals<br>
      3. Check your AI nutrition report<br>
      4. Follow your Weight Plan<br>
      5. Track weekly progress
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — LOG MY MEALS
# ══════════════════════════════════════════════════════════════════════════════
if page == "📋  Log My Meals":
    st.markdown("""
    <div class='hero-banner'>
      <h1>📋 Log My Meals</h1>
      <p>Set up your health profile once, then track every meal for AI-powered insights</p>
    </div>
    """, unsafe_allow_html=True)

    food_names = get_food_names()

    # ── Tabs: Profile | Meal Log ───────────────────────────────────────────────
    tab_profile, tab_log = st.tabs(["🧬  My Health Profile", "🍽️  Log a Meal"])

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 1 — PROFILE SETUP
    # ─────────────────────────────────────────────────────────────────────────
    with tab_profile:
        st.markdown("<div class='section-header'>Personal Details</div>",
                    unsafe_allow_html=True)
        st.markdown(
            "<div style='color:#9999cc; font-size:0.88rem; margin-bottom:1rem;'>"
            "Your profile helps us personalise calorie targets, nutrient recommendations, "
            "and AI predictions based on your body and health condition."
            "</div>", unsafe_allow_html=True)

        # Load existing profile if user name already present
        p_name_input = st.text_input(
            "👤 Full Name", placeholder="e.g. Priya Sharma", key="profile_name")

        existing = load_profile(p_name_input.strip()) if p_name_input.strip() else None

        col1, col2, col3 = st.columns(3, gap="medium")

        with col1:
            p_age = st.number_input(
                "🎂 Age (years)", min_value=10, max_value=90,
                value=int(existing["age"]) if existing else 25, step=1,
                key="p_age")
            p_weight = st.number_input(
                "⚖️ Weight (kg)", min_value=30.0, max_value=200.0,
                value=float(existing["weight_kg"]) if existing else 65.0,
                step=0.5, format="%.1f", key="p_weight")

        with col2:
            p_gender = st.selectbox(
                "⚧ Gender", GENDERS,
                index=GENDERS.index(existing["gender"]) if existing and existing["gender"] in GENDERS else 0,
                key="p_gender")
            p_height = st.number_input(
                "📏 Height (cm)", min_value=100.0, max_value=220.0,
                value=float(existing["height_cm"]) if existing else 165.0,
                step=0.5, format="%.1f", key="p_height")

        with col3:
            p_activity = st.selectbox(
                "🏃 Activity Level", ACTIVITY_LEVELS,
                index=ACTIVITY_LEVELS.index(existing["activity_level"])
                      if existing and existing.get("activity_level") in ACTIVITY_LEVELS else 2,
                key="p_activity",
                help="Sedentary = desk job; Lightly Active = walks 1-3×/week; "
                     "Moderately Active = exercise 3-5×/week; Very Active = 6-7×/week; "
                     "Extremely Active = physical job + daily training")

            ex_diseases = existing.get("diseases", []) if existing else []
            p_diseases  = st.multiselect(
                "🩺 Health Conditions (select all that apply)",
                options=DISEASES_LIST,
                default=[d for d in ex_diseases if d in DISEASES_LIST],
                key="p_diseases")

        # Diet preference — full-width row below the 3-column grid
        ex_diet = existing.get("diet_preference", "Non-Vegetarian") if existing else "Non-Vegetarian"
        diet_icons = {"🌱 Vegetarian": "Vegetarian",
                      "🥚 Eggetarian": "Eggetarian",
                      "🍗 Non-Vegetarian": "Non-Vegetarian"}
        diet_display = [k for k, v in diet_icons.items() if v == ex_diet]
        diet_default = diet_display[0] if diet_display else "🍗 Non-Vegetarian"
        p_diet_raw = st.radio(
            "🥗 Dietary Preference",
            list(diet_icons.keys()),
            index=list(diet_icons.keys()).index(diet_default),
            horizontal=True,
            key="p_diet",
            help="Vegetarian: no eggs or meat • Eggetarian: eggs OK, no meat/fish • Non-Vegetarian: all foods")
        p_diet = diet_icons[p_diet_raw]

        if p_weight and p_height:
            bmi_val  = compute_bmi(p_weight, p_height)
            bmi_cat, bmi_emoji = bmi_category(bmi_val)
            badge_cls = bmi_badge_class(bmi_cat)
            st.markdown(
                f"<div style='margin:0.6rem 0; color:#9999cc; font-size:0.9rem;'>"
                f"BMI Preview: <b style='color:#E8E8F0;'>{bmi_val}</b>"
                f"<span class='bmi-badge {badge_cls}'>{bmi_emoji} {bmi_cat}</span>"
                f"</div>", unsafe_allow_html=True)

        save_col, _ = st.columns([0.3, 0.7])
        with save_col:
            if st.button("💾 Save Profile", key="save_profile_btn"):
                if not p_name_input.strip():
                    st.warning("⚠️ Please enter your name before saving.")
                else:
                    profile_data = {
                        "user":           p_name_input.strip(),
                        "age":            p_age,
                        "gender":         p_gender,
                        "weight_kg":      p_weight,
                        "height_cm":      p_height,
                        "diseases":       p_diseases,
                        "activity_level": p_activity,
                        "diet_preference":p_diet,
                    }
                    save_profile(profile_data)
                    targets = compute_personalized_targets(profile_data)
                    st.success(
                        f"✅ Profile saved for **{p_name_input.strip()}**!  "
                        f"Your daily calorie target: **{targets['calories']} kcal** | "
                        f"Protein target: **{targets['protein_g']} g**"
                    )

        # Show saved profiles table
        with st.expander("📋 View All Saved Profiles"):
            ensure_profile_file()
            df_profiles = pd.read_csv(PROFILE_PATH)
            if not df_profiles.empty:
                st.dataframe(df_profiles, use_container_width=True, hide_index=True)
            else:
                st.info("No profiles saved yet.")

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 2 — MEAL LOG
    # ─────────────────────────────────────────────────────────────────────────
    with tab_log:
        st.markdown("<div class='section-header'>Your Meal Details</div>",
                    unsafe_allow_html=True)

        col_form, col_preview = st.columns([1.1, 0.9], gap="large")

        with col_form:
            user_name  = st.text_input("👤 Your Name", placeholder="e.g. Priya Sharma",
                                       key="log_username")
            log_date   = st.date_input("📅 Date", value=datetime.date.today(),
                                       key="log_date")
            meal_type  = st.selectbox("🍽️ Meal Type", MEAL_TYPES, key="meal_type_sel")
            food_item  = st.selectbox("🥘 Select Food", food_names, key="food_sel")
            quantity_g = st.number_input(
                "⚖️ Quantity (grams)", min_value=10, max_value=1000,
                value=100, step=10, key="qty_input")
            submitted  = st.button("✅ Save Meal Entry", key="save_meal_btn")

            if submitted:
                if not user_name.strip():
                    st.warning("⚠️ Please enter your name.")
                else:
                    save_log_entry(user_name.strip(), log_date,
                                   meal_type, food_item, quantity_g)
                    st.success(
                        f"✅ **{food_item}** ({quantity_g} g) logged for "
                        f"**{meal_type}** on {log_date}!")

        with col_preview:
            st.markdown("<div class='section-header'>Food Preview</div>",
                        unsafe_allow_html=True)
            info  = get_food_info(food_item) if food_item else {}
            scale = quantity_g / 100.0
            if info:
                st.markdown(f"<h4 style='color:#6C63FF;'>{food_item}</h4>",
                            unsafe_allow_html=True)
                st.markdown(
                    f"<div style='color:#9999cc; font-size:0.82rem;'>Per {quantity_g} g serving</div>",
                    unsafe_allow_html=True)
                rows = [
                    ("🔥 Calories",  f"{info['calories']      * scale:.0f} kcal"),
                    ("💪 Protein",   f"{info['protein_g']     * scale:.1f} g"),
                    ("🩸 Iron",      f"{info['iron_mg']       * scale:.2f} mg"),
                    ("🍊 Vitamin C", f"{info['vitamin_c_mg']  * scale:.1f} mg"),
                    ("🌿 Fiber",     f"{info['fiber_g']       * scale:.1f} g"),
                    ("🍞 Carbs",     f"{info['carbs_g']       * scale:.1f} g"),
                    ("🧈 Fat",       f"{info['fat_g']         * scale:.1f} g"),
                ]
                c1, c2 = st.columns(2)
                for i, (lbl, val) in enumerate(rows):
                    target = c1 if i % 2 == 0 else c2
                    target.markdown(
                        f"<div class='metric-card'>"
                        f"<div class='label'>{lbl}</div>"
                        f"<div class='value'>{val}</div>"
                        f"</div>", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("<div class='section-header'>Recent Meal Logs</div>",
                    unsafe_allow_html=True)
        logs = load_logs()
        if not logs.empty:
            recent = logs.sort_values("date", ascending=False).head(15)
            st.dataframe(
                recent[["user","date","meal_type","food_item","quantity_g"]].rename(
                    columns={"user":"User","date":"Date","meal_type":"Meal",
                             "food_item":"Food","quantity_g":"Qty (g)"}),
                use_container_width=True, hide_index=True)
        else:
            st.info("No meal logs yet. Start logging above! 🌱")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — MY NUTRITION REPORT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊  My Nutrition Report":
    st.markdown("""
    <div class='hero-banner'>
      <h1>📊 My Nutrition Report</h1>
      <p>Personalised 7-day analysis powered by your health profile and AI</p>
    </div>
    """, unsafe_allow_html=True)

    col_in, col_tip = st.columns([0.4, 0.6], gap="large")
    with col_in:
        report_user = st.text_input(
            "👤 Enter your name to load report",
            placeholder="e.g. Priya Sharma", key="report_user")
    with col_tip:
        st.info("💡 Make sure you have **saved your profile** (Log My Meals → My Health Profile) "
                "and logged meals for the last 7 days.")

    if report_user.strip():
        # ── Load profile ───────────────────────────────────────────────────
        profile = load_profile(report_user.strip())

        if not profile:
            st.warning(
                f"⚠️ No profile found for **{report_user}**. "
                "Please go to **Log My Meals → My Health Profile** and save your details first.")
            st.stop()

        # ── Compute personalized targets ───────────────────────────────────
        targets = compute_personalized_targets(profile)

        # ── Profile summary bar ────────────────────────────────────────────
        bmi_val          = compute_bmi(float(profile["weight_kg"]), float(profile["height_cm"]))
        bmi_cat, bmi_emj = bmi_category(bmi_val)
        bmi_cls          = bmi_badge_class(bmi_cat)
        diseases         = profile.get("diseases", [])
        disease_badges   = "".join(
            f"<span style='background:rgba(255,255,255,0.08); border-radius:20px; "
            f"padding:2px 10px; margin:2px 3px; font-size:0.78rem; color:#ddd; "
            f"border:1px solid rgba(255,255,255,0.15); display:inline-block;'>{d}</span>"
            for d in diseases
        ) if diseases else "<span style='color:#555577; font-size:0.82rem;'>None reported</span>"

        st.markdown(f"""
        <div class='profile-card'>
          <div style='display:flex; flex-wrap:wrap; gap:1.5rem; align-items:center;'>
            <div>
              <div style='color:#9999cc; font-size:0.72rem; text-transform:uppercase; letter-spacing:1px;'>Name</div>
              <div style='color:#E8E8F0; font-weight:600;'>{profile['user']}</div>
            </div>
            <div>
              <div style='color:#9999cc; font-size:0.72rem; text-transform:uppercase; letter-spacing:1px;'>Age / Gender</div>
              <div style='color:#E8E8F0; font-weight:600;'>{int(profile['age'])} yrs / {profile['gender']}</div>
            </div>
            <div>
              <div style='color:#9999cc; font-size:0.72rem; text-transform:uppercase; letter-spacing:1px;'>Weight / Height</div>
              <div style='color:#E8E8F0; font-weight:600;'>{profile['weight_kg']} kg / {profile['height_cm']} cm</div>
            </div>
            <div>
              <div style='color:#9999cc; font-size:0.72rem; text-transform:uppercase; letter-spacing:1px;'>BMI</div>
              <div style='color:#E8E8F0; font-weight:600;'>{bmi_val}
                <span class='bmi-badge {bmi_cls}'>{bmi_emj} {bmi_cat}</span>
              </div>
            </div>
            <div>
              <div style='color:#9999cc; font-size:0.72rem; text-transform:uppercase; letter-spacing:1px;'>Activity</div>
              <div style='color:#E8E8F0; font-weight:600;'>{profile.get('activity_level','—')}</div>
            </div>
            <div>
              <div style='color:#9999cc; font-size:0.72rem; text-transform:uppercase; letter-spacing:1px;'>Health Conditions</div>
              <div style='margin-top:3px;'>{disease_badges}</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Load weekly data ───────────────────────────────────────────────
        with st.spinner("🔍 Analysing your nutrition data…"):
            daily_df, weekly_avg = get_weekly_averages(report_user.strip())

        if not weekly_avg:
            st.warning(
                f"⚠️ No meal logs found for **{report_user}** in the last 7 days. "
                "Please log some meals first.")
            st.stop()

        # ── Summary metric cards (vs personalized targets) ─────────────────
        st.markdown("<div class='section-header'>📈 Your 7-Day Daily Averages</div>",
                    unsafe_allow_html=True)
        st.markdown(
            "<div style='color:#7777aa; font-size:0.82rem; margin-bottom:0.8rem;'>"
            "Numbers are based on your health profile — not generic population values.</div>",
            unsafe_allow_html=True)

        def intake_vs_target(val, target):
            pct = (val / target * 100) if target else 0
            color = "#43E97B" if pct >= 90 else "#FF6584"
            return color, f"{pct:.0f}%"

        metric_items = [
            ("🔥 Calories",  weekly_avg.get("calories", 0),     targets["calories"],    "kcal"),
            ("💪 Protein",   weekly_avg.get("protein_g", 0),    targets["protein_g"],   "g/day"),
            ("🩸 Iron",      weekly_avg.get("iron_mg", 0),       targets["iron_mg"],     "mg/day"),
            ("🍊 Vitamin C", weekly_avg.get("vitamin_c_mg", 0), targets["vitamin_c_mg"],"mg/day"),
            ("🌿 Fiber",     weekly_avg.get("fiber_g", 0),       targets["fiber_g"],     "g/day"),
        ]
        cols = st.columns(5)
        for col, (lbl, val, tgt, unit) in zip(cols, metric_items):
            clr, pct_s = intake_vs_target(val, tgt)
            col.markdown(f"""
            <div class='metric-card'>
              <div class='label'>{lbl}</div>
              <div class='value' style='color:{clr};'>{val:.1f}</div>
              <div class='unit'>{unit}</div>
              <div style='font-size:0.7rem; color:{clr}; margin-top:4px;'>{pct_s} of target ({tgt})</div>
            </div>""", unsafe_allow_html=True)

        # ── Bar chart + Macros pie ─────────────────────────────────────────
        st.markdown(
            "<div class='section-header'>📊 Intake vs Your Personalised Targets</div>",
            unsafe_allow_html=True)
        ch_col1, ch_col2 = st.columns([0.65, 0.35], gap="large")
        with ch_col1:
            st.plotly_chart(make_bar_chart(weekly_avg, targets),
                            use_container_width=True, config={"displayModeBar": False})
        with ch_col2:
            st.markdown(
                "<div style='color:#9999cc; font-size:0.85rem; text-align:center; "
                "padding-top:0.5rem;'>Macro Distribution</div>",
                unsafe_allow_html=True)
            st.plotly_chart(make_macros_pie(weekly_avg),
                            use_container_width=True, config={"displayModeBar": False})

        # ── Calorie trend ──────────────────────────────────────────────────
        if not daily_df.empty and "calories" in daily_df.columns:
            st.markdown("<div class='section-header'>📅 Daily Calorie Trend</div>",
                        unsafe_allow_html=True)
            st.plotly_chart(
                make_calories_line(daily_df, targets["calories"]),
                use_container_width=True, config={"displayModeBar": False})

        # ── AI Prediction ──────────────────────────────────────────────────
        st.markdown("<div class='section-header'>🤖 AI Nutrition Status</div>",
                    unsafe_allow_html=True)

        model_input = {
            "avg_protein":   weekly_avg.get("protein_g",   0),
            "avg_iron":      weekly_avg.get("iron_mg",      0),
            "avg_vitamin_c": weekly_avg.get("vitamin_c_mg", 0),
            "avg_fiber":     weekly_avg.get("fiber_g",      0),
            "avg_calories":  weekly_avg.get("calories",     0),
        }

        try:
            label = predict_nutrition_status(model_input, profile)
            rec   = get_recommendations(label, profile)

            badge_cls     = status_class(label)
            label_display = label.replace("_", " ").title()

            st.markdown(f"""
            <div style='text-align:center; margin:1.2rem 0;'>
              <div style='color:#9999cc; font-size:0.85rem; margin-bottom:8px;'>Predicted Status</div>
              <span class='status-badge {badge_cls}'>{label_display}</span>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class='about-card' style='text-align:center; margin-bottom:1rem;'>
              <p style='font-size:1rem; color:#E8E8F0; margin:0;'>{rec["message"]}</p>
            </div>
            """, unsafe_allow_html=True)

            # Tips + Foods
            tip_col, food_col = st.columns(2, gap="large")
            with tip_col:
                st.markdown("<div class='section-header'>💡 Dietary Tips</div>",
                            unsafe_allow_html=True)
                for tip in rec["tips"]:
                    st.markdown(f"<div class='tip-item'>• {tip}</div>",
                                unsafe_allow_html=True)
            with food_col:
                if rec["foods"]:
                    st.markdown("<div class='section-header'>🥘 Recommended Foods</div>",
                                unsafe_allow_html=True)
                    for food in rec["foods"]:
                        st.markdown(f"""
                        <div class='food-card'>
                          <div class='food-name'>🍽️ {food['name']}</div>
                          <div class='food-reason'>{food['reason']}</div>
                        </div>""", unsafe_allow_html=True)

        except FileNotFoundError:
            st.error("⚠️ **ML model not found.**  Run `python train_model.py` first.")

        # ── Disease-Specific Guidance ──────────────────────────────────────
        if diseases:
            st.markdown(
                "<div class='section-header'>🩺 Condition-Specific Dietary Guidance</div>",
                unsafe_allow_html=True)
            st.markdown(
                "<div style='color:#9999cc; font-size:0.85rem; margin-bottom:1rem;'>"
                "Tailored advice based on your reported health conditions.</div>",
                unsafe_allow_html=True)

            disease_tips = get_disease_tips(diseases)
            cols_d = st.columns(min(len(disease_tips), 2), gap="large")
            for i, (disease, tips) in enumerate(disease_tips.items()):
                color = DISEASE_COLORS.get(disease, "#6C63FF")
                with cols_d[i % 2]:
                    tips_html = "".join(
                        f"<div class='disease-tip-item' "
                        f"style='border-left:3px solid {color};'>• {t}</div>"
                        for t in tips
                    )
                    st.markdown(f"""
                    <div class='disease-card'
                         style='background:rgba(255,255,255,0.03);
                                border-color:{color}40;'>
                      <h4 style='color:{color};'>
                        {disease}
                      </h4>
                      {tips_html}
                    </div>""", unsafe_allow_html=True)

        # ── Personalized Target Table ──────────────────────────────────────
        with st.expander("📐 Your Full Personalised Daily Targets"):
            tgt_df = pd.DataFrame([
                {"Nutrient": NUTRIENT_LABELS.get(k, k), "Your Target": v,
                 "Your Avg (7d)": round(weekly_avg.get(k, 0), 2)}
                for k, v in targets.items()
            ])
            st.dataframe(tgt_df, use_container_width=True, hide_index=True)

        # ── Detailed daily log ─────────────────────────────────────────────
        with st.expander("📋 View Detailed 7-Day Log"):
            logs  = load_logs()
            today = pd.Timestamp.today().normalize()
            cutoff = today - pd.Timedelta(days=6)
            user_logs = logs[
                (logs["user"] == report_user.strip()) &
                (pd.to_datetime(logs["date"]) >= cutoff)
            ]
            if not user_logs.empty:
                st.dataframe(
                    user_logs.rename(columns={
                        "user":"User","date":"Date","meal_type":"Meal",
                        "food_item":"Food","quantity_g":"Qty (g)"}),
                    use_container_width=True, hide_index=True)
            else:
                st.write("No logs in this period.")

    else:
        st.markdown("""
        <div style='text-align:center; padding:3rem; color:#555577;'>
          <div style='font-size:4rem;'>👆</div>
          <div style='font-size:1.05rem; margin-top:0.5rem;'>
            Enter your name above to load your personalised report
          </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — WEIGHT PLAN
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚖️  Weight Plan":
    st.markdown("""
    <div class='hero-banner'>
      <h1>⚖️ Weight Management Plan</h1>
      <p>Safe, personalised plans to gain or lose weight — based on your BMI, health & activity</p>
    </div>
    """, unsafe_allow_html=True)

    col_in, col_tip = st.columns([0.4, 0.6], gap="large")
    with col_in:
        wp_user = st.text_input("👤 Enter your name to load your plan",
                                placeholder="e.g. Priya Sharma", key="wp_user")
    with col_tip:
        st.info("💡 Your profile must be saved in **Log My Meals → My Health Profile** first.")

    if wp_user.strip():
        profile = load_profile(wp_user.strip())
        if not profile:
            st.warning(f"⚠️ No profile found for **{wp_user}**. Please save your profile first.")
            st.stop()

        bmi_val       = compute_bmi(float(profile["weight_kg"]), float(profile["height_cm"]))
        bmi_cat, bmi_emj = bmi_category(bmi_val)
        bmi_cls       = bmi_badge_class(bmi_cat)
        rec_goal, rec_reason = get_weight_goal_recommendation(profile)
        # Pick diet preference from saved profile (default Non-Vegetarian for old profiles)
        diet_pref = profile.get("diet_preference", "Non-Vegetarian")
        if not diet_pref or str(diet_pref) == "nan":
            diet_pref = "Non-Vegetarian"
        _DIET_ICON = {"Vegetarian": "🌱", "Eggetarian": "🥚", "Non-Vegetarian": "🍗"}
        diet_icon  = _DIET_ICON.get(diet_pref, "🍗")
        _DIET_COLOR = {"Vegetarian": "#43E97B", "Eggetarian": "#FDCB6E", "Non-Vegetarian": "#FF6584"}
        diet_color = _DIET_COLOR.get(diet_pref, "#FF6584")

        # ── BMI + Goal Assessment ─────────────────────────────────────────────
        st.markdown("<div class='section-header'>📊 Your BMI Assessment</div>",
                    unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            st.markdown(f"""
            <div class='metric-card'>
              <div class='label'>Current BMI</div>
              <div class='value'>{bmi_val}</div>
              <div style='margin-top:6px;'>
                <span class='bmi-badge {bmi_cls}'>{bmi_emj} {bmi_cat}</span>
              </div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class='metric-card'>
              <div class='label'>Current Weight</div>
              <div class='value'>{profile['weight_kg']}</div>
              <div class='unit'>kg</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class='metric-card'>
              <div class='label'>AI Recommendation</div>
              <div class='value' style='font-size:1.1rem; padding-top:4px;'>{rec_goal}</div>
            </div>""", unsafe_allow_html=True)

        # Diet preference badge
        st.markdown(
            f"<div style='margin:0.4rem 0 1rem 0;'>"
            f"<span style='background:rgba(255,255,255,0.06); border:1px solid {diet_color}40; "
            f"border-radius:50px; padding:0.3rem 1rem; font-size:0.88rem; color:{diet_color}; font-weight:600;'>"
            f"{diet_icon} {diet_pref} Plan</span>"
            f"<span style='color:#7777aa; font-size:0.8rem; margin-left:10px;'>"
            f"Meal plan and food guide are customised for your preference. "
            f"Update in Log My Meals → My Health Profile.</span></div>",
            unsafe_allow_html=True)

        st.markdown(f"""
        <div class='about-card' style='margin:0.4rem 0 0.8rem 0;'>
          <p style='color:#c8c8e8; margin:0; font-size:0.92rem;'>
            🤖 <b>AI Suggestion:</b> {rec_reason}
          </p>
        </div>""", unsafe_allow_html=True)

        # ── Goal Selection ────────────────────────────────────────────────────
        st.markdown("<div class='section-header'>🎯 Set Your Goal</div>",
                    unsafe_allow_html=True)
        goal_options = [GOAL_LOSE, GOAL_GAIN, GOAL_MAINTAIN]
        default_goal_idx = goal_options.index(rec_goal) if rec_goal in goal_options else 0
        sel_goal = st.radio("Choose your goal:", goal_options,
                            index=default_goal_idx, horizontal=True, key="wp_goal")

        col_tw, col_wks = st.columns([0.5, 0.5], gap="medium")
        with col_tw:
            target_weight = st.number_input(
                "🎯 Target Weight (kg)",
                min_value=30.0, max_value=200.0,
                value=float(profile["weight_kg"]) + (-5 if sel_goal == GOAL_LOSE else 5),
                step=0.5, format="%.1f", key="wp_target")

        plan = compute_weight_plan(profile, sel_goal, target_weight)

        with col_wks:
            weeks_label = f"~{plan['weeks_to_goal']} weeks" if plan.get("weeks_to_goal") else "—"
            monthly = round(abs(plan["weekly_change_kg"]) * 4.3, 1)
            st.markdown(f"""
            <div class='metric-card' style='margin-top:1.6rem;'>
              <div class='label'>Estimated Timeline</div>
              <div class='value'>{weeks_label}</div>
              <div class='unit'>≈ {monthly} kg/month at safe rate</div>
            </div>""", unsafe_allow_html=True)

        # ── Calorie & Macro Plan ──────────────────────────────────────────────
        st.markdown("<div class='section-header'>🔥 Your Daily Calorie & Macro Plan</div>",
                    unsafe_allow_html=True)

        deficit_label = "Deficit" if sel_goal == GOAL_LOSE else ("Surplus" if sel_goal == GOAL_GAIN else "Balance")
        deficit_color = "#FF6584" if sel_goal == GOAL_LOSE else ("#43E97B" if sel_goal == GOAL_GAIN else "#6C63FF")

        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        for col_m, (lbl, val, unit) in zip(
            [mc1, mc2, mc3, mc4, mc5],
            [
                ("🔥 TDEE (Maintenance)", plan["tdee"], "kcal/day"),
                (f"🎯 Daily Target", plan["daily_target"], "kcal/day"),
                (f"⚡ {deficit_label}", abs(plan["calorie_deficit_surplus"]), "kcal/day"),
                ("💪 Protein", plan["protein_g"], "g/day"),
                ("🌿 Carbs / Fat", f"{plan['carbs_g']}g / {plan['fat_g']}g", ""),
            ]
        ):
            color = deficit_color if "Target" in lbl or deficit_label in lbl else "#6C63FF"
            col_m.markdown(f"""
            <div class='metric-card'>
              <div class='label'>{lbl}</div>
              <div class='value' style='color:{color}; font-size:1.4rem;'>{val}</div>
              <div class='unit'>{unit}</div>
            </div>""", unsafe_allow_html=True)

        # ── 7-Day Meal Plan ───────────────────────────────────────────────────
        st.markdown("<div class='section-header'>📅 Your 7-Day Indian Meal Plan</div>",
                    unsafe_allow_html=True)
        st.markdown(
            f"<div style='color:#9999cc; font-size:0.85rem; margin-bottom:1rem;'>"
            f"Designed for <b style='color:#6C63FF;'>{sel_goal}</b> — "
            f"target ~{plan['daily_target']} kcal/day. "
            f"<span style='color:{diet_color};'>{diet_icon} {diet_pref}</span> — "
            f"non-veg items auto-replaced for your preference. "
            f"Rotate foods within the same meal category as needed.</div>",
            unsafe_allow_html=True)

        meal_plan = get_weekly_meal_plan(sel_goal)
        day_tabs  = st.tabs(list(meal_plan.keys()))

        MEAL_ICONS = {"Breakfast": "🌅", "Lunch": "☀️", "Snack": "🍎", "Dinner": "🌙"}

        for tab_obj, (day_name, day_data) in zip(day_tabs, meal_plan.items()):
            with tab_obj:
                for meal_key, icon in MEAL_ICONS.items():
                    raw_items = day_data.get(meal_key, [])
                    items     = filter_meal_items(raw_items, diet_pref)
                    if not items:
                        continue
                    meal_kcal = sum(it[2] for it in items)
                    st.markdown(
                        f"<div style='font-weight:700; color:#6C63FF; font-size:0.95rem; "
                        f"margin:0.8rem 0 0.3rem 0;'>{icon} {meal_key} "
                        f"<span style='color:#9999cc; font-size:0.78rem; font-weight:400;'>"
                        f"(~{meal_kcal} kcal)</span></div>",
                        unsafe_allow_html=True)
                    rows_html = "".join(
                        f"<tr style='border-bottom:1px solid rgba(108,99,255,0.1);'>"
                        f"<td style='padding:6px 10px; color:#E8E8F0;'>{it[0]}</td>"
                        f"<td style='padding:6px 10px; color:#aaaacc; white-space:nowrap;'>{it[1]}</td>"
                        f"<td style='padding:6px 10px; color:#43E97B; text-align:right;'>{it[2]} kcal</td>"
                        f"<td style='padding:6px 10px; color:#7777aa; font-size:0.8rem;'>{it[3]}</td>"
                        f"</tr>"
                        for it in items
                    )
                    st.markdown(
                        f"<table style='width:100%; border-collapse:collapse; "
                        f"background:rgba(26,26,46,0.6); border-radius:10px;'>"
                        f"<thead><tr style='border-bottom:2px solid rgba(108,99,255,0.3);'>"
                        f"<th style='padding:6px 10px; color:#9999cc; text-align:left;'>Food</th>"
                        f"<th style='padding:6px 10px; color:#9999cc; text-align:left;'>Qty</th>"
                        f"<th style='padding:6px 10px; color:#9999cc; text-align:right;'>Kcal</th>"
                        f"<th style='padding:6px 10px; color:#9999cc; text-align:left;'>Note</th>"
                        f"</tr></thead><tbody>{rows_html}</tbody></table>",
                        unsafe_allow_html=True)

                total_kcal = day_data.get("approx_kcal", 0)
                tip_text   = day_data.get("tip", "")
                st.markdown(
                    f"<div style='margin-top:0.8rem; padding:0.6rem 1rem; "
                    f"background:rgba(108,99,255,0.1); border-radius:10px; "
                    f"display:flex; justify-content:space-between; align-items:center;'>"
                    f"<span style='color:#9999cc; font-size:0.85rem;'>"
                    f"📊 Approx. Day Total: <b style='color:#43E97B;'>{total_kcal} kcal</b></span>"
                    f"</div>",
                    unsafe_allow_html=True)
                if tip_text:
                    st.markdown(f"<div class='tip-item' style='margin-top:6px;'>💡 {tip_text}</div>",
                                unsafe_allow_html=True)

        # ── Foods to Prioritise & Limit ───────────────────────────────────────
        st.markdown("<div class='section-header'>🥘 Foods to Prioritise & Limit</div>",
                    unsafe_allow_html=True)
        food_guide = get_goal_foods(sel_goal, diet_pref)
        fc1, fc2 = st.columns(2, gap="large")

        with fc1:
            st.markdown("<div style='color:#43E97B; font-weight:700; margin-bottom:0.5rem;'>"
                        "✅ Include More Often</div>", unsafe_allow_html=True)
            for name, reason in food_guide.get("prioritise", []):
                st.markdown(f"""
                <div class='food-card'>
                  <div class='food-name'>🟢 {name}</div>
                  <div class='food-reason'>{reason}</div>
                </div>""", unsafe_allow_html=True)

        with fc2:
            st.markdown("<div style='color:#FF6584; font-weight:700; margin-bottom:0.5rem;'>"
                        "❌ Limit or Avoid</div>", unsafe_allow_html=True)
            for name, reason in food_guide.get("limit", []):
                st.markdown(f"""
                <div class='food-card' style='border-color:rgba(255,101,132,0.25);'>
                  <div class='food-name' style='color:#FF6584;'>🔴 {name}</div>
                  <div class='food-reason'>{reason}</div>
                </div>""", unsafe_allow_html=True)

        # ── Weekly Motivation Tips ────────────────────────────────────────────
        st.markdown("<div class='section-header'>💪 Week-by-Week Journey Tips</div>",
                    unsafe_allow_html=True)
        for tip in get_weekly_tips(sel_goal):
            st.markdown(f"<div class='tip-item'>{tip}</div>", unsafe_allow_html=True)

        # ── Progress Tracker ──────────────────────────────────────────────────
        st.markdown("<div class='section-header'>📈 Progress Tracker</div>",
                    unsafe_allow_html=True)

        log_c, chart_c = st.columns([0.35, 0.65], gap="large")
        with log_c:
            st.markdown("<div style='color:#9999cc; font-size:0.85rem; margin-bottom:0.5rem;'>"
                        "Log your weight every Thursday morning for consistency.</div>",
                        unsafe_allow_html=True)
            w_date   = st.date_input("📅 Date", value=datetime.date.today(), key="w_date")
            w_weight = st.number_input("⚖️ Current Weight (kg)",
                                       min_value=30.0, max_value=200.0,
                                       value=float(profile["weight_kg"]),
                                       step=0.1, format="%.1f", key="w_weight")
            if st.button("📝 Log Weight", key="log_weight_btn"):
                save_weight_log(wp_user.strip(), w_date, w_weight)
                st.success(f"✅ Weight {w_weight} kg logged for {w_date}!")

        with chart_c:
            wlogs = load_weight_logs(wp_user.strip())
            if len(wlogs) >= 1:
                start_w = float(wlogs["weight_kg"].iloc[0])
                current_w = float(wlogs["weight_kg"].iloc[-1])
                change = round(current_w - start_w, 1)
                change_color = "#43E97B" if (
                    (sel_goal == GOAL_LOSE and change < 0) or
                    (sel_goal == GOAL_GAIN and change > 0)
                ) else "#FF6584"

                sc1, sc2, sc3 = st.columns(3)
                for sc, (lbl, val, unit) in zip(
                    [sc1, sc2, sc3],
                    [("Start Weight", start_w, "kg"),
                     ("Current Weight", current_w, "kg"),
                     ("Total Change", (("+" if change > 0 else "") + str(change)), "kg")]):
                    sc.markdown(f"""
                    <div class='metric-card'>
                      <div class='label'>{lbl}</div>
                      <div class='value' style='font-size:1.4rem; color:{change_color if "Change" in lbl else "#6C63FF"};'>{val}</div>
                      <div class='unit'>{unit}</div>
                    </div>""", unsafe_allow_html=True)

                if len(wlogs) >= 2:
                    st.plotly_chart(
                        make_weight_chart(wlogs, start_w, target_weight, sel_goal),
                        use_container_width=True, config={"displayModeBar": False})
                else:
                    st.info("📊 Log at least 2 data points to see your progress chart.")
            else:
                st.info("Log your weight using the form to start tracking your progress 📊")

        # ── Safety Guidelines ─────────────────────────────────────────────────
        st.markdown("<div class='section-header'>🛡️ Safety Guidelines</div>",
                    unsafe_allow_html=True)
        guidelines, disease_cautions = get_safety_guidelines(sel_goal, profile)

        g_col1, g_col2 = st.columns(2, gap="large")
        for i, (title, desc) in enumerate(guidelines):
            with (g_col1 if i % 2 == 0 else g_col2):
                st.markdown(f"""
                <div class='about-card' style='padding:1rem 1.2rem; margin:0.4rem 0;'>
                  <div style='font-weight:700; color:#6C63FF; font-size:0.9rem;
                              margin-bottom:0.4rem;'>{title}</div>
                  <div style='color:#c8c8e8; font-size:0.85rem; line-height:1.6;'>{desc}</div>
                </div>""", unsafe_allow_html=True)

        if disease_cautions:
            st.markdown("<div class='section-header'>🩺 Condition-Specific Cautions</div>",
                        unsafe_allow_html=True)
            for disease, caution in disease_cautions.items():
                color = DISEASE_COLORS.get(disease, "#6C63FF")
                st.markdown(f"""
                <div class='disease-card'
                     style='background:rgba(255,255,255,0.03); border-color:{color}40;'>
                  <h4 style='color:{color}; margin:0 0 0.4rem 0;'>{disease}</h4>
                  <div style='color:#c8c8e8; font-size:0.88rem;'>{caution}</div>
                </div>""", unsafe_allow_html=True)

    else:
        st.markdown("""
        <div style='text-align:center; padding:3rem; color:#555577;'>
          <div style='font-size:4rem;'>👆</div>
          <div style='font-size:1.05rem; margin-top:0.5rem;'>
            Enter your name above to load your personalised weight plan
          </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — ABOUT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️  About":
    st.markdown("""
    <div class='hero-banner'>
      <h1>ℹ️ About NutriAI Advisor</h1>
      <p>AI-Powered Personalised Nutrition Guidance for Everyday Indians</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown("""
        <div class='about-card'>
          <h3>🎯 What is NutriAI?</h3>
          <p style='color:#c8c8e8; line-height:1.7;'>
            NutriAI Advisor is a machine-learning powered nutrition tracking and advisory
            application tailored for Indian diets. It analyses your eating habits over 7 days
            and predicts whether you have nutritional deficiencies in
            <b>protein, iron, vitamin C,</b> or <b>dietary fiber</b>.
          </p>
          <p style='color:#c8c8e8; line-height:1.7;'>
            What sets it apart: recommendations are <b>personalised</b> using your age,
            gender, body weight, height, activity level, and health conditions — not
            generic population averages.
          </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class='about-card'>
          <h3>🤖 The ML Model</h3>
          <p style='color:#c8c8e8; line-height:1.7;'>
            A <b>Random Forest Classifier</b> trained on 600+ synthetic data points.
            The model uses 7 features: 5 nutritional averages, BMI, and activity level.
          </p>
          <ul style='color:#aaaacc; line-height:2;'>
            <li>✅ Balanced</li>
            <li>🔴 Protein Deficient</li>
            <li>🔴 Iron Deficient</li>
            <li>🔴 Vitamin C Deficient</li>
            <li>🔴 Fiber Deficient</li>
          </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class='about-card'>
          <h3>🔬 Personalisation Engine</h3>
          <ul style='color:#aaaacc; line-height:2.2;'>
            <li>📐 <b style='color:#6C63FF;'>BMR / TDEE</b> — Mifflin-St Jeor equation for personalised calorie targets</li>
            <li>💪 <b style='color:#6C63FF;'>Protein</b> — scales with body weight × activity factor</li>
            <li>🩸 <b style='color:#6C63FF;'>Iron</b> — gender & age-specific (women &lt;50 need 18 mg vs 8 mg)</li>
            <li>🩺 <b style='color:#6C63FF;'>10 Conditions</b> — disease-specific dietary guidance panels</li>
          </ul>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class='about-card'>
          <h3>🛠️ Tech Stack</h3>
          <ul style='color:#aaaacc; line-height:2.2;'>
            <li>🐍 <b style='color:#6C63FF;'>Python 3.10+</b> — Core language</li>
            <li>📊 <b style='color:#6C63FF;'>Pandas & NumPy</b> — Data manipulation</li>
            <li>🤖 <b style='color:#6C63FF;'>Scikit-learn</b> — Random Forest ML</li>
            <li>🎨 <b style='color:#6C63FF;'>Streamlit</b> — Interactive web UI</li>
            <li>📈 <b style='color:#6C63FF;'>Plotly</b> — Beautiful charts</li>
          </ul>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class='about-card'>
          <h3>📋 How to Use</h3>
          <ol style='color:#aaaacc; line-height:2.2;'>
            <li>Run <code style='color:#6C63FF;'>python train_model.py</code> once</li>
            <li>Launch with <code style='color:#6C63FF;'>streamlit run app.py</code></li>
            <li>Go to <b>Log My Meals → My Health Profile</b> and fill your details</li>
            <li>Log daily meals in <b>Log My Meals → Log a Meal</b></li>
            <li>After 2–7 days, view <b>My Nutrition Report</b></li>
          </ol>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class='about-card' style='text-align:center; margin-top:0.5rem;'>
      <p style='color:#555577; font-size:0.82rem; margin:0;'>
        ⚠️ <b>Disclaimer:</b> NutriAI Advisor is for informational purposes only.
        Always consult a registered dietitian or physician for personalised medical nutrition advice.
      </p>
    </div>
    """, unsafe_allow_html=True)
