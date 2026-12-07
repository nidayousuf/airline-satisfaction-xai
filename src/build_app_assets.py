"""Small precomputed assets for the app (run after explain.py):  python src/build_app_assets.py

- artifacts/demo_passengers.csv : 300 random held-out test passengers for the "load example" button
  (lets the deployed app demo real cases without shipping the full dataset)
- artifacts/global_importance.csv : mean |SHAP| per feature on 2,000 test passengers, overall and by class
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARTIFACTS, DISPLAY, FEATURES, RANDOM_STATE, clean, load_raw  # noqa: E402
from explain import impute, load_explainers, load_model  # noqa: E402

model = load_model()
shap_exp, _ = load_explainers()
X_test, y_test = clean(load_raw("test"))

demo = impute(model, X_test.sample(300, random_state=RANDOM_STATE + 1))
demo["actual_satisfied"] = y_test.loc[X_test.sample(300, random_state=RANDOM_STATE + 1).index].values
demo.to_csv(ARTIFACTS / "demo_passengers.csv", index=False)

sample = X_test.sample(2000, random_state=RANDOM_STATE + 2)
Xs = impute(model, sample)
vals = np.asarray(shap_exp.shap_values(Xs))
if vals.ndim == 3:
    vals = vals[..., 1]
absv = pd.DataFrame(np.abs(vals), columns=FEATURES)
cls = sample["travel_class"].values
out = pd.DataFrame({
    "feature": FEATURES,
    "label": [DISPLAY[f] for f in FEATURES],
    "all": absv.mean().values,
    "business": absv[cls == 2].mean().values,
    "economy": absv[cls < 2].mean().values,      # Eco + Eco Plus
}).sort_values("all", ascending=False)
out.to_csv(ARTIFACTS / "global_importance.csv", index=False)
print(out.head(10).round(4).to_string(index=False))
