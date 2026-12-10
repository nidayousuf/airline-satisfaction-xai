"""SkyVoice — explainable airline passenger satisfaction app.

Run locally:  streamlit run app.py
The app only LOADS saved artifacts (model + explainers); it never retrains.
"""
import json

import joblib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from common import ARTIFACTS, CATEGORY_MAPS, DISPLAY, FEATURES, RATINGS  # noqa: E402
from explain import (LIMITATIONS, OUTPUT_SCALE, explain_one, load_explainers,  # noqa: E402
                     load_model, recommend)

st.set_page_config(page_title="SkyVoice · Flight Satisfaction Explainer", page_icon="✈️", layout="wide")

VIDEO_FILE = ROOT / "static" / "background.mp4"
VIDEO_URL = "app/static/background.mp4"          # served by Streamlit static file serving
GREEN, RED, BLUE, INK = "#2a9d8f", "#e76f51", "#1d4e89", "#1b263b"

RATING_UI = {   # feature -> (icon, short label, question)
    "wifi": ("📶", "Inflight wifi", "How was the in-flight wifi?"),
    "time_convenient": ("🕒", "Departure/arrival time", "Were the flight times convenient?"),
    "online_booking": ("💻", "Online booking", "How easy was online booking?"),
    "gate_location": ("🚪", "Gate location", "How convenient was the gate location?"),
    "food_drink": ("🍽️", "Food & drink", "How was the food and drink?"),
    "online_boarding": ("📱", "Online boarding", "How smooth was online boarding?"),
    "seat_comfort": ("💺", "Seat comfort", "How comfortable was your seat?"),
    "entertainment": ("🎬", "Entertainment", "How was the in-flight entertainment?"),
    "onboard_service": ("🧑‍✈️", "On-board service", "How was the on-board service?"),
    "leg_room": ("🦵", "Leg room", "How was the leg room?"),
    "baggage": ("🧳", "Baggage handling", "How was baggage handling?"),
    "checkin": ("🛂", "Check-in", "How was the check-in service?"),
    "inflight_service": ("🥤", "In-flight service", "How was the in-flight service?"),
    "cleanliness": ("🧼", "Cleanliness", "How clean was the aircraft?"),
}
LABELS = {
    "gender": {0: "Female", 1: "Male"},
    "customer_type": {0: "First-time / disloyal customer", 1: "Loyal customer"},
    "travel_type": {0: "Personal travel", 1: "Business travel"},
    "travel_class": {0: "Economy", 1: "Economy Plus", 2: "Business"},
}
RANGES = {"age": (7, 85), "flight_distance": (31, 4983), "departure_delay": (0, 1600), "arrival_delay": (0, 1600)}
DEFAULTS = {"gender": 0, "customer_type": 1, "age": 35, "travel_type": 1, "travel_class": 0,
            "flight_distance": 800, "departure_delay": 0, "arrival_delay": 0, **{r: 3 for r in RATINGS}}


# ----------------------------------------------------------------------------- loading (cached, no training)
@st.cache_resource(show_spinner="Loading model and explainers…")
def load_all():
    model = load_model()
    shap_exp, lime_exp = load_explainers()
    meta = json.loads((ARTIFACTS / "model_meta.json").read_text())
    demo = pd.read_csv(ARTIFACTS / "demo_passengers.csv")
    gi = pd.read_csv(ARTIFACTS / "global_importance.csv")
    surrogate = joblib.load(ARTIFACTS / "global_surrogate.joblib")
    surrogate_meta = json.loads((ARTIFACTS / "global_surrogate_meta.json").read_text())
    return model, shap_exp, lime_exp, meta, demo, gi, surrogate, surrogate_meta


MODEL, SHAP_EXP, LIME_EXP, META, DEMO, GLOBAL_IMP, SURROGATE, SURROGATE_META = load_all()


@st.cache_data(show_spinner="Explaining the prediction with LIME and SHAP…", max_entries=64)
def compute(values: tuple, seed: int) -> dict:
    x = pd.DataFrame([values], columns=FEATURES)
    r = explain_one(MODEL, SHAP_EXP, LIME_EXP, x, seed=seed)
    r["lime"].pop("exp")                                   # keep the result serialisable for caching
    return r


def predict(values: dict) -> float:
    return float(MODEL.predict_proba(pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES))[0, 1])


# ----------------------------------------------------------------------------- state
ss = st.session_state
ss.setdefault("page", "welcome")
ss.setdefault("inputs", DEFAULTS.copy())
ss.setdefault("actual", None)
ss.setdefault("video_on", True)
for f in FEATURES:                                         # widget keys mirror the stored inputs
    ss.setdefault(f"in_{f}", ss.inputs[f])


def set_inputs(values: dict, actual=None):
    ss.inputs = {f: (int(round(values[f]))) for f in FEATURES}
    for f in FEATURES:
        ss[f"in_{f}"] = ss.inputs[f]
    ss.actual = actual
    ss._demo_ref = dict(ss.inputs) if actual is not None else None


def go_to(page):
    ss.page = page
    st.rerun()


# ----------------------------------------------------------------------------- styling
def inject_css(page: str):
    use_video = ss.video_on and VIDEO_FILE.exists() and page in ("welcome", "survey")
    if use_video:
        bg = (f'<video autoplay muted loop playsinline class="bg-video"><source src="{VIDEO_URL}" type="video/mp4"></video>'
              '<div class="bg-overlay"></div>')
    else:
        bg = '<div class="bg-sky"></div><div class="plane">✈️</div>' if page != "results" else '<div class="bg-soft"></div>'
    st.markdown(bg + """
<style>
  .stApp, [data-testid="stHeader"] {background: transparent !important;}
  .bg-video {position: fixed; inset: 0; width: 100vw; height: 100vh; object-fit: cover; z-index: -2;}
  .bg-overlay {position: fixed; inset: 0; z-index: -1; background: linear-gradient(180deg, rgba(10,25,47,.55), rgba(10,25,47,.35));}
  .bg-sky {position: fixed; inset: 0; z-index: -2; background: linear-gradient(180deg, #0b3d91 0%, #3a7bd5 45%, #a8d8ff 100%);}
  .bg-soft {position: fixed; inset: 0; z-index: -2; background: linear-gradient(180deg, #e9f1fb 0%, #f7fafc 60%);}
  .plane {position: fixed; top: 12vh; left: -10vw; font-size: 48px; z-index: -1; animation: fly 18s linear infinite; opacity:.85}
  @keyframes fly {from {transform: translateX(0) rotate(0deg);} to {transform: translateX(120vw) rotate(0deg);}}
  .block-container {padding-top: 2rem; max-width: 1200px;}
  .st-key-resultcard, .st-key-tabcard {background: rgba(255,255,255,.95); border-radius: 18px; padding: 1rem 1.4rem; box-shadow: 0 6px 24px rgba(0,0,0,.10);}
  .glass {background: rgba(255,255,255,.92); border-radius: 18px; padding: 1.4rem 1.6rem; box-shadow: 0 8px 30px rgba(0,0,0,.18); margin-bottom: 1rem;}
  .hero {text-align:center; color:white; padding: 9vh 0 3vh 0; text-shadow: 0 2px 12px rgba(0,0,0,.45);}
  .hero h1 {font-size: 3.2rem; margin-bottom: .2rem; color: white;}
  .hero p {font-size: 1.25rem; opacity: .95;}
  .pill {display:inline-block; padding:.25rem .7rem; border-radius:999px; font-weight:600; font-size:.85rem; margin:.15rem;}
  .pill-green {background:#d8f3ee; color:#1d6f65;} .pill-red {background:#fde4dc; color:#a23b20;} .pill-blue {background:#dce9f8; color:#1d4e89;}
  .verdict {font-size: 1.6rem; font-weight: 700; margin: .2rem 0 .6rem 0;}
  .rec {border-left: 6px solid #2a9d8f; background:#f4fbfa; border-radius: 10px; padding:.8rem 1rem; margin-bottom:.7rem;}
  .small {font-size:.85rem; color:#4a5568;}
  section[data-testid="stSidebar"] {background: rgba(255,255,255,.96);}
  div[data-testid="stForm"] {background: rgba(255,255,255,.93); border-radius: 18px; border: none; box-shadow: 0 8px 30px rgba(0,0,0,.2);}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- validation
def validate(v: dict) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    for f, (lo, hi) in RANGES.items():
        val = v.get(f)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            errors.append(f"**{DISPLAY[f]}** is required.")
        elif not lo <= val <= hi:
            errors.append(f"**{DISPLAY[f]}** must be between {lo} and {hi} (got {val}).")
    for f, mapping in LABELS.items():
        if v.get(f) not in mapping:
            errors.append(f"Please choose a value for **{DISPLAY[f]}**.")
    missing = [RATING_UI[r][1] for r in RATINGS if v.get(r) is None]
    if missing:
        errors.append("Please rate every service (choose **N/A** if you did not use it): " + ", ".join(missing) + ".")
    for r in RATINGS:
        if v.get(r) is not None and v[r] not in range(0, 6):
            errors.append(f"**{DISPLAY[r]}** must be 0 (N/A) to 5.")
    if not errors:
        if v["arrival_delay"] + 60 < v["departure_delay"]:
            warnings.append("Arrival delay is much smaller than departure delay. That is possible (time made up in the air) but unusual; please double-check.")
        if v["travel_type"] == 0 and v["travel_class"] == 2:
            warnings.append("Personal travel in Business class is rare in the training data, so the model is less certain here.")
        na = sum(v[r] == 0 for r in RATINGS)
        if na >= 4:
            warnings.append(f"{na} services are marked N/A. Few training passengers skipped that many questions, so treat the result with care.")
    return errors, warnings


# ----------------------------------------------------------------------------- charts
def gauge(p: float, height=260):
    color = GREEN if p >= .5 else RED
    size = 44 if height >= 260 else 32
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%", "valueformat": ".1f", "font": {"size": size, "color": color}},
        title={"text": "Chance of being satisfied", "font": {"size": 15}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": color, "thickness": .35},
               "steps": [{"range": [0, 50], "color": "#fde4dc"}, {"range": [50, 100], "color": "#d8f3ee"}],
               "threshold": {"line": {"color": INK, "width": 3}, "value": 50}}))
    fig.update_layout(height=height, margin=dict(l=20, r=20, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def short(f):
    return RATING_UI[f][1] if f in RATING_UI else DISPLAY[f]


def value_text(f, v):
    if f in LABELS:
        return LABELS[f][int(v)]
    if f in RATING_UI:
        return "N/A" if v == 0 else f"{int(v)}/5"
    return f"{int(v):,}"


def shap_waterfall(res, values, k=8):
    sv = pd.Series(res["shap"]["values"])
    top = sv.abs().sort_values(ascending=False).index[:k]
    rest = sv.drop(top).sum()
    labels = ["Average passenger (baseline)"] + [f"{short(f)} = {value_text(f, values[f])}  ({sv[f]:+.3f})" for f in top]
    measures = ["absolute"] + ["relative"] * len(top)
    ys = [res["shap"]["base_value"]] + [sv[f] for f in top]
    if abs(rest) > 0:
        labels.append(f"{len(sv) - k} other features  ({rest:+.3f})"); measures.append("relative"); ys.append(rest)
    labels.append("This passenger (model output)"); measures.append("total"); ys.append(0)
    fig = go.Figure(go.Waterfall(
        orientation="h", measure=measures, y=labels, x=ys,
        text=["" if m == "relative" else f"{(res['shap']['base_value'] if i == 0 else res['shap']['reconstructed']):.3f}"
              for i, (y, m) in enumerate(zip(ys, measures))], textposition="outside", cliponaxis=False,
        increasing={"marker": {"color": GREEN}}, decreasing={"marker": {"color": RED}},
        totals={"marker": {"color": BLUE}}, connector={"line": {"color": "#a0aec0"}}))
    fig.update_layout(height=460, margin=dict(l=10, r=30, t=40, b=10), xaxis_title="Probability of 'Satisfied'",
                      title="SHAP: how each answer moves the prediction", showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", xaxis_range=[0, 1.12])
    fig.update_yaxes(autorange="reversed", tickfont={"size": 11})
    return fig


def lime_bars(res, k=8):
    w = pd.Series(res["lime"]["weights"])
    rules = res["lime"]["rules"]
    top = w.abs().sort_values(ascending=False).index[:k][::-1]
    def rule_label(f):
        r = rules.get(f, f)
        if f in LABELS and "=" in r:                        # categorical rule, e.g. travel_type=0
            return f"{short(f)} = {LABELS[f][int(float(r.split('=')[-1]))]}"
        for internal in sorted(FEATURES, key=len, reverse=True):
            if internal in r:
                return r.replace(internal, short(internal))
        return r
    fig = go.Figure(go.Bar(x=[w[f] for f in top], y=[rule_label(f) for f in top], orientation="h",
                           marker_color=[GREEN if w[f] > 0 else RED for f in top],
                           text=[f"{w[f]:+.3f}" for f in top], textposition="outside", cliponaxis=False))
    xs = [w[f] for f in top]
    pad = (max(xs + [0]) - min(xs + [0])) * 0.3
    fig.update_xaxes(range=[min(xs + [0]) - pad, max(xs + [0]) + pad])
    fig.update_layout(height=460, margin=dict(l=10, r=10, t=40, b=10), title="LIME: local surrogate weights",
                      xaxis_title="Effect on probability of 'Satisfied'", paper_bgcolor="rgba(0,0,0,0)")
    return fig


def team_summary(res: dict, recs: list) -> str:
    p = res["model_pred"]
    sv = pd.Series(res["shap"]["values"])
    up = [short(f) for f in sv.sort_values(ascending=False).index[:3] if sv[f] > 0.01]
    down = [short(f) for f in sv.sort_values().index[:3] if sv[f] < -0.01]
    if p >= .5:
        lines = [f"This passenger is **likely satisfied** (model estimate: {p:.1%})."]
    else:
        lines = [f"⚠️ This passenger is **likely neutral or dissatisfied** (chance of being satisfied: {p:.1%})."]
    if up:
        lines.append(f"**Working well:** {', '.join(up)}.")
    if down:
        lines.append(f"**Hurting the experience:** {', '.join(down)}.")
    if recs:
        r = recs[0]
        lines.append(f"**Fix first:** {r['label']} ({r['current']}/5 → {r['target']}/5 would move the estimate "
                     f"{r['prob_before']:.0%} → {r['prob_after']:.0%}). See *Recommendations*.")
    else:
        lines.append("**Fix first:** nothing urgent for this passenger.")
    lines.append("LIME and SHAP " + ("largely agree" if res["agree"]["topk_agreement"] >= 2 / 3 else "partly disagree")
                 + " on the main reasons.")
    return "  \n".join(lines)


def recommended_action(res: dict, recs: list) -> tuple[str, str]:
    """A single decision for the airline team, like 'discharge or not' in a hospital tool."""
    p = res["model_pred"]
    if p >= .5:
        return "ok", "✅ **Recommended action: no follow-up needed.** Keep the current service level for this passenger."
    if recs:
        r = recs[0]
        return "act", (f"⚠️ **Recommended action: follow up with this passenger.** Main reason: **{r['label']}** "
                       f"({r['current']}/5). {r['suggestion']}")
    sv = pd.Series(res["shap"]["values"])
    worst = sv.idxmin()
    return "act", (f"⚠️ **Recommended action: follow up with this passenger.** Main reason: **{short(worst)}** "
                   f"({value_text(worst, st.session_state.inputs[worst])}), which the airline cannot change directly, "
                   "so a personal apology or goodwill gesture is the best response.")


def lime_reliability(r2: float) -> tuple[str, str]:
    """Course rule: check local R² before reading LIME's weights (cut-offs are rules of thumb)."""
    if r2 >= 0.8:
        return "success", f"🟢 **LIME reliability: high** (local R² = {r2:.2f}). LIME's weights can be read directly for this passenger."
    if r2 >= 0.5:
        return "warning", (f"🟡 **LIME reliability: moderate** (local R² = {r2:.2f}). Trust LIME's main factors and their "
                           "direction, not the exact weights. SHAP is exact and drives the summary and recommendations.")
    return "error", (f"🔴 **LIME reliability: weak** (local R² = {r2:.2f}). LIME's simple model copies the black box poorly "
                     "here, so rely on SHAP for this passenger.")


def surrogate_path(values: dict) -> tuple[list[str], float]:
    """The global surrogate tree's rule path for one passenger, in plain words."""
    t = SURROGATE.tree_
    x = np.array([[values[f] for f in FEATURES]], dtype=float)
    node, steps = 0, []
    while t.children_left[node] != -1:
        f = FEATURES[t.feature[node]]
        thr = t.threshold[node]
        went_left = x[0, t.feature[node]] <= thr
        if f in LABELS:
            options = [lbl for code, lbl in LABELS[f].items() if (code <= thr) == went_left]
            steps.append(f"{short(f)} is {' or '.join(options)}")
        elif f in RATING_UI:
            k = int(np.floor(thr))                    # ratings are integers: x <= k.5 means "k or lower"
            if went_left:
                steps.append(f"{short(f)} is N/A" if k == 0 else f"{short(f)} rated {k} or lower")
            else:
                steps.append(f"{short(f)} rated {k + 1} or higher")
        else:
            steps.append(f"{short(f)} {'≤' if went_left else '>'} {thr:,.0f}")
        node = t.children_left[node] if went_left else t.children_right[node]
    return steps, float(t.value[node].ravel()[0])


# ----------------------------------------------------------------------------- sidebar
def sidebar():
    with st.sidebar:
        st.markdown("## ✈️ SkyVoice")
        st.caption("Explainable passenger-satisfaction predictor")
        ss.video_on = st.toggle("🎬 Background video", value=ss.video_on,
                                help="Plays on the welcome and survey screens. Results use a calm background so the charts stay readable.")
        if not VIDEO_FILE.exists():
            st.caption("No video file found at `static/background.mp4`, so an animated sky is shown instead.")
        if ss.page != "welcome":      # the welcome screen already shows these two actions as big buttons
            st.divider()
            if st.button("🎲 Load a random real passenger", width="stretch",
                         help="Picks a passenger from the held-out test set and fills in the survey."):
                row = DEMO.sample(1).iloc[0]
                set_inputs(row.to_dict(), actual=int(row["actual_satisfied"]))
                go_to("survey")
            if st.button("📝 Start a new survey", width="stretch",
                         help="Clears the answers and opens an empty survey."):
                set_inputs(DEFAULTS)
                go_to("survey")
            if ss.page == "results" and st.button("✏️ Edit my answers", width="stretch"):
                go_to("survey")
        st.divider()
        st.markdown("**Explanation settings**")
        st.number_input("LIME random seed", 0, 9999, 42, key="lime_seed",
                        help="LIME samples randomly. Change the seed to see how stable its explanation is.")
        st.slider("Recommendation target rating", 3, 5, 4, key="target_rating",
                  help="Recommendations test raising a low rating to this value.")
        st.divider()
        m = META["test_metrics"]
        st.markdown("**Model card**")
        st.markdown(f"Model: **{META['final_model']}**  \nTest ROC-AUC: **{m['roc_auc']:.3f}**  \n"
                    f"Test accuracy: **{m['accuracy']:.1%}**  \nDecision threshold: **0.50**")
        st.caption("Loaded from saved artifacts. Nothing is retrained when you ask for a prediction.")


# ----------------------------------------------------------------------------- pages
def page_welcome():
    st.markdown("""<div class="hero"><h1>How was your flight? ✈️</h1>
    <p>Rate your trip and our model will predict whether you are satisfied,<br>
    explain <b>why</b>, and suggest what the airline should fix first.</p></div>""", unsafe_allow_html=True)
    c = st.columns([1, 1, 1])
    with c[1]:
        if st.button("🛫  Start the survey", type="primary", width="stretch"):
            set_inputs(DEFAULTS)
            go_to("survey")
        if st.button("🎲  Try a real passenger", width="stretch"):
            row = DEMO.sample(1).iloc[0]
            set_inputs(row.to_dict(), actual=int(row["actual_satisfied"]))
            go_to("survey")
    st.markdown("""<div class="glass" style="margin-top:6vh"><b>How it works:</b>
    1️⃣ Fill in your trip details and rate 14 services &nbsp;→&nbsp; 2️⃣ A LightGBM model trained on 104k passengers predicts satisfaction
    &nbsp;→&nbsp; 3️⃣ LIME and SHAP explain the prediction &nbsp;→&nbsp; 4️⃣ What-if analysis turns it into recommendations.</div>""",
                unsafe_allow_html=True)


def page_survey():
    st.markdown('<div class="hero" style="padding:2vh 0 1vh 0"><h1 style="font-size:2.3rem">✈️ Passenger: rate your flight</h1>'
                '<p style="font-size:1.05rem">Your answers go to the airline team, who see a prediction, '
                'the reasons behind it and what to fix.</p></div>',
                unsafe_allow_html=True)
    with st.form("survey"):
        st.subheader("🧳 About you and your trip")
        c1, c2, c3, c4 = st.columns(4)
        c1.selectbox("Gender", [0, 1], format_func=LABELS["gender"].get, key="in_gender")
        c2.selectbox("Customer type", [1, 0], format_func=LABELS["customer_type"].get, key="in_customer_type")
        c3.selectbox("Type of travel", [1, 0], format_func=LABELS["travel_type"].get, key="in_travel_type")
        c4.selectbox("Class", [0, 1, 2], format_func=LABELS["travel_class"].get, key="in_travel_class")
        c1, c2, c3, c4 = st.columns(4)
        c1.number_input("Age", *RANGES["age"], step=1, key="in_age")
        c2.number_input("Flight distance (miles)", *RANGES["flight_distance"], step=50, key="in_flight_distance")
        c3.number_input("Departure delay (min)", *RANGES["departure_delay"], step=5, key="in_departure_delay")
        c4.number_input("Arrival delay (min)", *RANGES["arrival_delay"], step=5, key="in_arrival_delay")

        st.subheader("⭐ Rate the services")
        st.caption("1 = very poor, 5 = excellent. Choose **N/A** if you did not use a service.")
        cols = st.columns(2)
        for i, r in enumerate(RATINGS):
            icon, label, question = RATING_UI[r]
            with cols[i % 2]:
                st.segmented_control(f"{icon} {question}", options=[1, 2, 3, 4, 5, 0],
                                     format_func=lambda v: "N/A" if v == 0 else f"{v} ★",
                                     key=f"in_{r}", selection_mode="single")
        submitted = st.form_submit_button("🔮  Predict and explain", type="primary", width="stretch")

    if submitted:
        values = {f: ss[f"in_{f}"] for f in FEATURES}
        errors, warnings = validate(values)
        if errors:
            for e in errors:
                st.error(e, icon="⚠️")
            return
        ss.inputs = {f: int(values[f]) for f in FEATURES}
        ss.warnings = warnings
        if ss.get("_demo_ref") != ss.inputs:      # answers edited -> no longer the real test passenger
            ss.actual = None
        go_to("results")


def page_results():
    v = ss.inputs
    errors, warnings = validate(v)
    if errors:
        st.error("Some answers are invalid. Please edit the survey.")
        return
    values = tuple(float(v[f]) for f in FEATURES)
    res = compute(values, int(ss.lime_seed))
    p = res["model_pred"]

    for w in warnings:
        st.warning(w, icon="🔎")

    sv_all = pd.Series(res["shap"]["values"])
    recs = recommend(MODEL, pd.DataFrame([values], columns=FEATURES), sv_all,
                     target_rating=int(ss.target_rating), top_k=3)

    st.markdown("<h2 style='color:#1b263b;margin:0 0 .2rem 0'>🧑‍💼 Airline team view: prediction, reasons and fixes</h2>"
                "<p class='small' style='margin-bottom:.8rem'>What the model concludes from this passenger's survey, "
                "why, and what the team should fix first.</p>", unsafe_allow_html=True)
    card = st.container(key="resultcard")
    c1, c2 = card.columns([1, 1.4])
    with c1:
        st.plotly_chart(gauge(p), width="stretch", config={"displayModeBar": False})
    with c2:
        verdict = ("😊 Likely <span style='color:%s'>Satisfied</span>" % GREEN) if p >= .5 else \
                  ("😞 Likely <span style='color:%s'>Neutral or Dissatisfied</span>" % RED)
        st.markdown(f"<div class='verdict'>{verdict}</div>", unsafe_allow_html=True)
        st.markdown(f"<span class='pill pill-green'>P(Satisfied) = {res['proba'][1]:.3f}</span>"
                    f"<span class='pill pill-red'>P(Neutral/Dissatisfied) = {res['proba'][0]:.3f}</span>"
                    f"<span class='pill pill-blue'>Output scale: probability</span>", unsafe_allow_html=True)
        if ss.actual is not None:
            right = int(p >= .5) == ss.actual
            st.markdown(f"<span class='pill {'pill-green' if right else 'pill-red'}'>Real test-set passenger · actual answer: "
                        f"{'Satisfied' if ss.actual else 'Neutral or Dissatisfied'} · "
                        f"{'✅ model was right' if right else '❌ model was wrong'}</span>", unsafe_allow_html=True)
        st.markdown("#### Summary for the team")
        st.markdown(team_summary(res, recs))
        kind, text = recommended_action(res, recs)
        (st.success if kind == "ok" else st.warning)(text)

    tabs = st.container(key="tabcard").tabs(["🔍 Why?", "🧪 Diagnostics", "🤝 LIME vs SHAP", "💡 Recommendations", "🎛️ What-if",
                    "📊 Airline insights", "✅ Model check", "ℹ️ Limitations"])

    with tabs[0]:
        st.caption(f"Both methods explain the **same output**: {OUTPUT_SCALE}, using the 22 original survey fields. "
                   "Green pushes towards *Satisfied*, red towards *Dissatisfied*.")
        rel_kind, rel_text = lime_reliability(res["lime"]["fidelity_r2"])
        a, b = st.columns(2)
        a.plotly_chart(shap_waterfall(res, v), width="stretch")
        b.plotly_chart(lime_bars(res), width="stretch")
        with b:
            getattr(st, rel_kind)(rel_text)
        with st.expander("How to read these charts"):
            st.markdown("- **SHAP** starts from the average prediction over reference passengers (the baseline) and adds one "
                        "contribution per answer; the bars add up exactly to this passenger's prediction.\n"
                        "- **LIME** creates thousands of slightly changed versions of this passenger, asks the model about each, "
                        "and fits a simple weighted linear regression to their predicted probabilities around this point. Each bar is a weight in that simple model, "
                        "attached to a condition such as *wifi ≤ 2*.")

    with tabs[1]:
        st.markdown(f"**Explained output:** {OUTPUT_SCALE} for the class *Satisfied*.")
        l, s = st.columns(2)
        with l:
            st.markdown("##### LIME diagnostics")
            getattr(st, rel_kind)(rel_text)
            st.metric("Local weighted fidelity (R²)", f"{res['lime']['fidelity_r2']:.3f}",
                      help="How well LIME's simple model fits the black-box model on the weighted neighbourhood (1 = perfect).")
            st.metric("Black-box model prediction at this passenger", f"{p:.4f}")
            st.metric("LIME surrogate prediction at this passenger", f"{res['lime']['surrogate_pred']:.4f}",
                      delta=f"{res['lime']['surrogate_pred'] - p:+.4f} vs model", delta_color="off")
            if res["lime"]["surrogate_pred"] > 1 or res["lime"]["surrogate_pred"] < 0:
                st.info("The surrogate is a straight-line model, so it can predict outside 0–1. This happens when the model "
                        "is very confident (probability near 0 or 1) and a line cannot follow the curve closely.")
            st.caption(f"LIME seed: {int(ss.lime_seed)} · 5,000 perturbation samples · surrogate intercept {res['lime']['intercept']:.3f}")
        with s:
            st.markdown("##### SHAP diagnostics")
            st.metric("SHAP baseline (expected value)", f"{res['shap']['base_value']:.4f}",
                      help="Average model output over the background (reference) passengers.")
            st.metric("Sum of SHAP values", f"{float(pd.Series(res['shap']['values']).sum()):+.4f}")
            st.metric("Reconstructed output (baseline + sum)", f"{res['shap']['reconstructed']:.4f}")
            st.metric("Absolute reconstruction error", f"{res['shap']['abs_error']:.2e}",
                      help="|reconstructed − model prediction|. Near zero means SHAP's contributions add up exactly.")
            st.caption("TreeSHAP (interventional) on the LightGBM model, 100 background passengers.")

    with tabs[2]:
        ag = res["agree"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Top-3 feature agreement", f"{ag['topk_agreement']:.2f}", help="|shared top-3 features| / 3")
        c2.metric("Directional agreement (shared features)",
                  "n/a" if ag["directional_agreement"] != ag["directional_agreement"] else f"{ag['directional_agreement']:.2f}",
                  help="Among features in both top-3 lists, the share where LIME and SHAP agree on the sign.")
        c3.metric("Shared features", len(ag["shared"]))
        a, b = st.columns(2)
        a.markdown("**LIME top-3**  \n" + "  \n".join(f"{i+1}. {short(f)}" + (" ✅" if f in ag["shared"] else "") for i, f in enumerate(ag["lime_top"])))
        b.markdown("**SHAP top-3**  \n" + "  \n".join(f"{i+1}. {short(f)}" + (" ✅" if f in ag["shared"] else "") for i, f in enumerate(ag["shap_top"])))
        lw, sv = pd.Series(res["lime"]["weights"]), pd.Series(res["shap"]["values"])
        table = pd.DataFrame({"Feature": [DISPLAY[f] for f in FEATURES], "Your answer": [value_text(f, v[f]) for f in FEATURES],
                              "LIME weight": lw.values, "LIME rank": lw.abs().rank(ascending=False).astype(int).values,
                              "SHAP value": sv.values, "SHAP rank": sv.abs().rank(ascending=False).astype(int).values})
        table["Same direction"] = np.where(np.sign(lw.values) == np.sign(sv.values), "✅", "❌")
        st.dataframe(table.sort_values("SHAP rank"), hide_index=True, width="stretch",
                     column_config={"LIME weight": st.column_config.NumberColumn(format="%+.4f"),
                                    "SHAP value": st.column_config.NumberColumn(format="%+.4f")})
        st.caption("Ranks use absolute importance. Both methods are mapped to the same 22 original input features.")

    with tabs[3]:
        target = int(ss.target_rating)
        st.markdown(f"We test raising each **low-rated service that is pulling the prediction down** to **{target}/5**, "
                    "keeping everything else the same, and rank them by how much the predicted satisfaction rises.")
        if not recs:
            st.success("No low-rated service is pulling this prediction down noticeably. Nothing urgent to fix for this passenger. 🎉")
        for i, r in enumerate(recs, 1):
            icon = RATING_UI[r["feature"]][0]
            st.markdown(f"""<div class="rec"><b>{i}. {icon} {r['label']}</b> &nbsp;
            <span class="pill pill-blue">{r['current']}/5 → {r['target']}/5</span>
            <span class="pill pill-green">{r['prob_before']:.0%} → {r['prob_after']:.0%} ({r['gain']:+.0%})</span><br>
            <span class="small">💡 {r['suggestion']}</span></div>""", unsafe_allow_html=True)
        if len(recs) > 1:
            combo = dict(v)
            for r in recs:
                combo[r["feature"]] = target
            st.info(f"Fixing all {len(recs)} together: predicted satisfaction **{p:.0%} → {predict(combo):.0%}**.")
        st.caption("These are model-based what-if estimates, not guaranteed causal effects. Only services the airline can "
                   "change are considered; profile fields (age, class, customer type) are never recommended.")

    with tabs[4]:
        st.markdown("Move the sliders to see how the prediction would change. The model re-predicts instantly.")
        new = dict(v)
        cols = st.columns(3)
        for i, r in enumerate(RATINGS):
            icon, label, _ = RATING_UI[r]
            new[r] = cols[i % 3].select_slider(f"{icon} {label}", options=[0, 1, 2, 3, 4, 5], value=v[r],
                                               format_func=lambda x: "N/A" if x == 0 else f"{x}★", key=f"wi_{r}_{hash(values)}")
        d1, d2 = st.columns(2)
        new["departure_delay"] = d1.slider("Departure delay (min)", 0, 300, min(v["departure_delay"], 300), key=f"wi_dep_{hash(values)}")
        new["arrival_delay"] = d2.slider("Arrival delay (min)", 0, 300, min(v["arrival_delay"], 300), key=f"wi_arr_{hash(values)}")
        p_new = predict(new)
        g1, g2 = st.columns([1, 1])
        with g1:
            st.markdown(f"<div class='verdict' style='color:{GREEN if p_new >= .5 else RED}'>"
                        f"{'😊 Satisfied' if p_new >= .5 else '😞 Neutral or Dissatisfied'}</div>", unsafe_allow_html=True)
            st.progress(p_new, text=f"Chance of being satisfied: {p_new:.1%}  (was {p:.1%})")
        with g2:
            st.metric("What-if prediction", f"{p_new:.1%}", delta=f"{(p_new - p) * 100:+.1f} points vs original")
            changed = [f"{short(f)}: {value_text(f, v[f])} → {value_text(f, new[f])}" for f in FEATURES if new[f] != v[f]]
            st.markdown("**Changes:** " + ("; ".join(changed) if changed else "none yet"))
            if changed and st.button("🔍 Explain this what-if passenger", type="primary"):
                set_inputs(new, actual=None)
                st.rerun()

    with tabs[5]:
        group = st.radio("Passenger group", ["All passengers", "Business class", "Economy / Economy Plus"], horizontal=True)
        col = {"All passengers": "all", "Business class": "business", "Economy / Economy Plus": "economy"}[group]
        gi = GLOBAL_IMP.sort_values(col).tail(12)
        fig = go.Figure(go.Bar(x=gi[col], y=gi["label"], orientation="h", marker_color=BLUE,
                               text=[f"{x:.3f}" for x in gi[col]], textposition="outside"))
        fig.update_layout(height=460, margin=dict(l=10, r=40, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
                          xaxis_title="Mean |SHAP value| (average shift in probability)",
                          title=f"What drives satisfaction overall — {group.lower()}")
        st.plotly_chart(fig, width="stretch")
        st.caption("Computed once on 2,000 held-out test passengers and saved as an artifact.")

        st.markdown("#### One simple rulebook for everyone (global surrogate)")
        sm = SURROGATE_META
        st.markdown("A small **decision-tree regressor** was trained to copy the black box's predicted probabilities "
                    f"(depth {sm['max_depth']}, {sm['leaves']} rules). It is easy to read, but it is only a copy, so its "
                    "fidelity is shown first.")
        g1, g2, g3 = st.columns(3)
        g1.metric("Fidelity R² (vs LightGBM)", f"{sm['fidelity_r2_test']:.3f}",
                  help="How well the tree's probabilities match LightGBM's on the test set (1 = perfect copy).")
        g2.metric("Agrees with LightGBM's decision", f"{sm['class_agreement']:.1%}")
        g3.metric("Tree accuracy vs LightGBM", f"{sm['surrogate_accuracy']:.1%} vs {sm['black_box_accuracy']:.1%}")
        steps, leaf = surrogate_path(v)
        st.markdown("**This passenger's rule:** " + " → ".join(f"*{x}*" for x in steps)
                    + f" → typical chance of being satisfied: **{leaf:.0%}**  \n"
                    f"<span class='small'>(LightGBM's own prediction for this passenger: {p:.0%})</span>",
                    unsafe_allow_html=True)
        st.caption("The tree's first split is online boarding, then wifi and type of travel: the same factors SHAP ranks highest. "
                   "Because it is a simplified copy, it can differ from LightGBM for individual passengers.")

    with tabs[6]:
        st.markdown("Run the saved model on **real passengers from the held-out test set** (never seen in training) "
                    "and compare its prediction with what each passenger actually answered.")
        n = st.select_slider("Number of real passengers", options=[10, 20, 50, 100, 300], value=20)
        if st.button("▶️ Run the check", type="primary"):
            sample = DEMO.sample(n)
            probs = MODEL.predict_proba(sample[FEATURES])[:, 1]
            pred = (probs >= .5).astype(int)
            actual = sample["actual_satisfied"].astype(int).values
            acc = (pred == actual).mean()
            m1, m2, m3 = st.columns(3)
            m1.metric("Correct predictions", f"{(pred == actual).sum()} / {n}")
            m2.metric("Accuracy on this sample", f"{acc:.0%}")
            m3.metric("Accuracy on full test set", f"{META['test_metrics']['accuracy']:.1%}")
            name = {1: "😊 Satisfied", 0: "😞 Neutral/Dissatisfied"}
            st.dataframe(pd.DataFrame({
                "Class": [LABELS["travel_class"][int(c)] for c in sample["travel_class"]],
                "Wifi": sample["wifi"].astype(int).values, "Online boarding": sample["online_boarding"].astype(int).values,
                "P(Satisfied)": probs, "Model says": [name[x] for x in pred], "Passenger said": [name[x] for x in actual],
                "Match": np.where(pred == actual, "✅", "❌")}), hide_index=True, width="stretch",
                column_config={"P(Satisfied)": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})
            st.caption("A small sample can score a bit higher or lower than 96.5% by chance; the full test set "
                       "(25,976 passengers) is the reliable figure.")

    with tabs[7]:
        st.markdown("#### What these explanations can and cannot tell you")
        st.markdown(LIMITATIONS)
        st.markdown("- The model is correct about **96.5%** of the time on unseen passengers, so roughly 1 in 30 predictions is wrong.\n"
                    "- Rating **0** means *not applicable*; the model learned its own meaning for it from the data.\n"
                    "- Recommendations change one service at a time; in reality services often improve or fail together.")


# ----------------------------------------------------------------------------- main
inject_css(ss.page)
sidebar()
{"welcome": page_welcome, "survey": page_survey, "results": page_results}[ss.page]()
