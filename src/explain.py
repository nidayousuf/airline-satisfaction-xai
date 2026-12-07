"""Explanation pipeline shared by the Streamlit app and the evaluation script.

Both LIME and SHAP explain the SAME quantity: the model's predicted probability that the
passenger is "satisfied" (class 1), on the PROBABILITY scale, using the 22 ORIGINAL input
features (no one-hot columns, so every explanation maps 1:1 back to an input field).

Build the saved explainer artifacts once (after train.py):  python src/explain.py
"""
import sys
from pathlib import Path

import cloudpickle
import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.utils import check_random_state

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ARTIFACTS, CATEGORICAL, DISPLAY, FEATURES, RANDOM_STATE, RATINGS,  # noqa: E402
                    clean, load_raw)

CLASS_NAMES = ["Neutral/Dissatisfied", "Satisfied"]
OUTPUT_SCALE = "probability of 'Satisfied' (0–1)"
N_BACKGROUND = 100          # SHAP background rows (interventional TreeSHAP; shap caps at 100 by default)
N_LIME_TRAIN = 10_000       # rows used for LIME's feature statistics / discretizer
LIME_SAMPLES = 5_000        # perturbation samples per LIME explanation

# Services an airline can actually change -> eligible for recommendations
ACTIONABLE = RATINGS
SUGGESTIONS = {
    "wifi": "Improve in-flight wifi speed and coverage; offer a free wifi pass on the next flight.",
    "time_convenient": "Offer more convenient departure/arrival slots or proactive rebooking options.",
    "online_booking": "Simplify the online booking flow (fewer steps, clearer pricing, mobile-friendly).",
    "gate_location": "Improve gate signage and assign gates closer to lounges/security where possible.",
    "food_drink": "Refresh the meal menu and offer more choice (including pre-order options).",
    "online_boarding": "Make mobile boarding passes and online check-in faster and more reliable.",
    "seat_comfort": "Upgrade seat cushioning or offer seat-selection / upgrade vouchers.",
    "entertainment": "Expand the in-flight entertainment library and fix screen/headphone issues.",
    "onboard_service": "Run crew service training focused on attentiveness and courtesy.",
    "leg_room": "Offer extra-legroom seats at a discount or better seat-pitch configuration.",
    "baggage": "Speed up baggage delivery and add real-time bag tracking.",
    "checkin": "Add more check-in counters / self-service kiosks to cut queue time.",
    "inflight_service": "Improve in-flight service frequency and responsiveness to requests.",
    "cleanliness": "Increase cabin and lavatory cleaning checks during and between flights.",
}


# --------------------------------------------------------------------------- artifacts
def load_model():
    return joblib.load(ARTIFACTS / "model.joblib")


def impute(pipeline, x: pd.DataFrame) -> pd.DataFrame:
    """Apply the pipeline's fitted imputer so SHAP, LIME and the model see identical inputs."""
    x = x[FEATURES].astype(float)
    return pd.DataFrame(pipeline.named_steps["impute"].transform(x), columns=FEATURES)


def make_predict_fn(pipeline):
    """LIME passes numpy arrays; the pipeline expects a DataFrame with feature names."""
    def predict_fn(arr):
        return pipeline.predict_proba(pd.DataFrame(np.atleast_2d(arr), columns=FEATURES))
    return predict_fn


def build_explainers(pipeline, X_train: pd.DataFrame):
    rng = np.random.RandomState(RANDOM_STATE)
    X_imp = pd.DataFrame(pipeline.named_steps["impute"].transform(X_train), columns=FEATURES)

    background = X_imp.iloc[rng.choice(len(X_imp), N_BACKGROUND, replace=False)]
    shap_explainer = shap.TreeExplainer(pipeline.named_steps["model"], data=background,
                                        feature_perturbation="interventional",
                                        model_output="probability")

    lime_rows = X_imp.iloc[rng.choice(len(X_imp), N_LIME_TRAIN, replace=False)].values
    return shap_explainer, make_lime_explainer(lime_rows)


def make_lime_explainer(lime_rows: np.ndarray) -> LimeTabularExplainer:
    """LIME's explainer is rebuilt from its saved training rows instead of being unpickled.

    Its discretizer stores small lambda functions, and pickled lambdas break when the
    artifact is loaded under a different Python version (e.g. saved on 3.13, served on 3.14).
    Rebuilding from the same rows with the same random_state gives identical explanations.
    """
    explainer = LimeTabularExplainer(
        lime_rows, feature_names=FEATURES, class_names=CLASS_NAMES,
        categorical_features=[FEATURES.index(c) for c in CATEGORICAL],
        mode="classification", discretize_continuous=True, random_state=RANDOM_STATE)
    explainer.training_rows = np.asarray(lime_rows)
    return explainer


def save_explainers(shap_explainer, lime_explainer):
    with open(ARTIFACTS / "shap_explainer.pkl", "wb") as f:
        cloudpickle.dump(shap_explainer, f)
    np.save(ARTIFACTS / "lime_training.npy", lime_explainer.training_rows)


def load_explainers():
    with open(ARTIFACTS / "shap_explainer.pkl", "rb") as f:
        shap_explainer = cloudpickle.load(f)
    lime_explainer = make_lime_explainer(np.load(ARTIFACTS / "lime_training.npy"))
    return shap_explainer, lime_explainer


# --------------------------------------------------------------------------- explanations
def shap_explain(shap_explainer, x: pd.DataFrame, model_proba: float) -> dict:
    vals = np.asarray(shap_explainer.shap_values(x[FEATURES]))
    if vals.ndim == 3:                    # some models return (n, features, classes)
        vals = vals[..., 1]
    vals = vals.reshape(-1)[: len(FEATURES)] if vals.ndim == 1 else vals[0]
    base = shap_explainer.expected_value
    base = float(np.ravel(base)[-1])      # class-1 baseline if a pair is returned
    recon = base + float(vals.sum())
    return {"values": pd.Series(vals, index=FEATURES), "base_value": base,
            "reconstructed": recon, "abs_error": abs(recon - model_proba)}


def lime_explain(lime_explainer, predict_fn, x: pd.DataFrame, seed: int | None = None,
                 num_samples: int = LIME_SAMPLES) -> dict:
    if seed is not None:                  # used for the seed-stability experiment
        lime_explainer.random_state = check_random_state(seed)
        lime_explainer.base.random_state = lime_explainer.random_state
    exp = lime_explainer.explain_instance(x[FEATURES].values[0], predict_fn, labels=(1,),
                                          num_features=len(FEATURES), num_samples=num_samples)
    weights = pd.Series(0.0, index=FEATURES)
    for idx, w in exp.as_map()[1]:
        weights.iloc[idx] = w
    rules = {FEATURES[idx]: rule for (rule, _), (idx, _) in zip(exp.as_list(label=1), exp.as_map()[1])}
    return {"weights": weights, "rules": rules, "fidelity_r2": float(exp.score),
            "surrogate_pred": float(np.ravel(exp.local_pred)[0]),
            "intercept": float(exp.intercept[1]), "exp": exp}


def agreement(lime_w: pd.Series, shap_v: pd.Series, k: int = 3) -> dict:
    """Top-k overlap (|shared| / k) and sign agreement on the shared features."""
    top_l = list(lime_w.abs().sort_values(ascending=False).index[:k])
    top_s = list(shap_v.abs().sort_values(ascending=False).index[:k])
    shared = [f for f in top_l if f in top_s]
    same_sign = [f for f in shared if np.sign(lime_w[f]) == np.sign(shap_v[f])]
    return {"lime_top": top_l, "shap_top": top_s, "shared": shared,
            "topk_agreement": len(shared) / k,
            "directional_agreement": (len(same_sign) / len(shared)) if shared else np.nan,
            "same_sign": same_sign}


def recommend(pipeline, x: pd.DataFrame, shap_v: pd.Series, target_rating: int = 4,
              top_k: int = 3) -> list[dict]:
    """What-if: raise each low, negatively-contributing actionable rating to target_rating."""
    base_p = float(pipeline.predict_proba(x[FEATURES])[0, 1])
    recs = []
    for f in ACTIONABLE:
        cur = x[f].iloc[0]
        if cur == 0 or cur >= target_rating or shap_v[f] >= 0:   # 0 = not applicable
            continue
        x_new = x[FEATURES].copy()
        x_new[f] = target_rating
        new_p = float(pipeline.predict_proba(x_new)[0, 1])
        recs.append({"feature": f, "label": DISPLAY[f], "current": int(cur), "target": target_rating,
                     "prob_before": base_p, "prob_after": new_p, "gain": new_p - base_p,
                     "suggestion": SUGGESTIONS[f]})
    recs.sort(key=lambda r: -r["gain"])
    return [r for r in recs if r["gain"] > 0.005][:top_k]


def explain_one(pipeline, shap_explainer, lime_explainer, x: pd.DataFrame,
                seed: int | None = RANDOM_STATE) -> dict:
    x = impute(pipeline, x)
    proba = pipeline.predict_proba(x)[0]
    p1 = float(proba[1])
    sh = shap_explain(shap_explainer, x, p1)
    li = lime_explain(lime_explainer, make_predict_fn(pipeline), x, seed=seed)
    return {"proba": proba, "pred_class": int(p1 >= 0.5), "model_pred": p1,
            "shap": sh, "lime": li, "agree": agreement(li["weights"], sh["values"])}


def plain_language(res: dict) -> str:
    p = res["model_pred"]
    verdict = "likely **satisfied**" if p >= 0.5 else "likely **neutral or dissatisfied**"
    sv = res["shap"]["values"]
    up = [DISPLAY[f] for f in sv.sort_values(ascending=False).index[:3] if sv[f] > 0.01]
    down = [DISPLAY[f] for f in sv.sort_values().index[:3] if sv[f] < -0.01]
    lines = [f"The model thinks this passenger is {verdict} (estimated chance of being satisfied: {p:.1%})."]
    if up:
        lines.append(f"What pushed the estimate **up** the most: {', '.join(up)}.")
    if down:
        lines.append(f"What pulled it **down** the most: {', '.join(down)}.")
    agree = res["agree"]["topk_agreement"]
    lines.append("The two explanation methods (LIME and SHAP) "
                 + ("largely agree" if agree >= 2 / 3 else "partly disagree")
                 + " on the most important factors.")
    return " ".join(lines)


LIMITATIONS = (
    "These explanations describe **how the model reacts** to the answers, not proven causes: "
    "they show patterns learned from past survey data, and changing one service will not "
    "guarantee a different outcome. LIME uses random sampling, so its result can shift slightly "
    "between runs; SHAP's numbers depend on the reference passengers it compares against. "
    "Features that move together (such as departure and arrival delay) can share or swap "
    "credit, and the survey answers and the satisfaction label were collected at the same time."
)


if __name__ == "__main__":
    model = load_model()
    X_train, _ = clean(load_raw("train"))
    s_exp, l_exp = build_explainers(model, X_train)
    save_explainers(s_exp, l_exp)
    print("Saved shap_explainer.pkl and lime_explainer.pkl")

    # quick self-check on a few test rows
    X_test, _ = clean(load_raw("test"))
    s_exp, l_exp = load_explainers()
    for i in [0, 1, 2]:
        r = explain_one(model, s_exp, l_exp, impute(model, X_test.iloc[[i]]))
        print(f"row {i}: p={r['model_pred']:.3f} | SHAP base={r['shap']['base_value']:.3f} "
              f"recon={r['shap']['reconstructed']:.3f} err={r['shap']['abs_error']:.2e} | "
              f"LIME R2={r['lime']['fidelity_r2']:.3f} surrogate={r['lime']['surrogate_pred']:.3f} | "
              f"top3 agree={r['agree']['topk_agreement']:.2f} dir={r['agree']['directional_agreement']}")
        print("   LIME top:", r["agree"]["lime_top"], "| SHAP top:", r["agree"]["shap_top"])
        print("   recs:", [(d["feature"], round(d["gain"], 3)) for d in recommend(model, impute(model, X_test.iloc[[i]]), r["shap"]["values"])])
