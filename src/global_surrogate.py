"""Global surrogate (Chapter 19): a shallow decision-tree REGRESSOR that imitates the black box.

The surrogate is trained on the LightGBM model's predicted probabilities (not the true labels),
so it is a regression problem and its fidelity is measured with R².
Run from project root:  python src/global_surrogate.py
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor, export_text, plot_tree

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARTIFACTS, DISPLAY, EXPERIMENTS, FEATURES, RANDOM_STATE, clean, load_raw  # noqa: E402
from explain import impute, load_model  # noqa: E402

OUT = EXPERIMENTS / "global_surrogate"
OUT.mkdir(parents=True, exist_ok=True)

model = load_model()
X_train, _ = clean(load_raw("train"))
X_test, y_test = clean(load_raw("test"))
Xtr, Xte = impute(model, X_train), impute(model, X_test)
f_tr = model.predict_proba(Xtr)[:, 1]          # black-box probabilities = surrogate targets
f_te = model.predict_proba(Xte)[:, 1]

rows = []
for depth in [2, 3, 4, 5, 6, 8]:
    tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=200, random_state=RANDOM_STATE).fit(Xtr, f_tr)
    g = tree.predict(Xte)
    bb, sg = (f_te >= .5).astype(int), (g >= .5).astype(int)
    rows.append({"max_depth": depth, "leaves": tree.get_n_leaves(),
                 "fidelity_r2_test": r2_score(f_te, g),
                 "class_agreement": (bb == sg).mean(),
                 "surrogate_accuracy": (sg == y_test.values).mean()})
res = pd.DataFrame(rows)
res.to_csv(OUT / "depth_vs_fidelity.csv", index=False)
print(res.round(4).to_string(index=False))

DEPTH = 4                                       # readable for non-technical users
tree = DecisionTreeRegressor(max_depth=DEPTH, min_samples_leaf=200, random_state=RANDOM_STATE).fit(Xtr, f_tr)
g = tree.predict(Xte)
bb, sg, y = (f_te >= .5).astype(int), (g >= .5).astype(int), y_test.values
groups = {
    "both_correct": int(((bb == y) & (sg == y)).sum()),
    "black_box_correct_surrogate_wrong": int(((bb == y) & (sg != y)).sum()),
    "surrogate_correct_black_box_wrong": int(((bb != y) & (sg == y)).sum()),
    "both_wrong": int(((bb != y) & (sg != y)).sum()),
}
summary = {"max_depth": DEPTH, "leaves": int(tree.get_n_leaves()),
           "fidelity_r2_test": float(r2_score(f_te, g)), "class_agreement": float((bb == sg).mean()),
           "black_box_accuracy": float((bb == y).mean()), "surrogate_accuracy": float((sg == y).mean()),
           "four_groups": groups}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
(OUT / "tree_rules.txt").write_text(export_text(tree, feature_names=[DISPLAY[f] for f in FEATURES], decimals=1))
joblib.dump(tree, ARTIFACTS / "global_surrogate.joblib")
imp = pd.Series(tree.feature_importances_, index=[DISPLAY[f] for f in FEATURES]).sort_values(ascending=False)
imp.to_csv(OUT / "surrogate_feature_importance.csv", header=["importance"])
print(json.dumps(summary, indent=2)); print(imp.head(8).round(3))

fig, ax = plt.subplots(figsize=(16, 6.5))
plot_tree(tree, max_depth=3, feature_names=[DISPLAY[f] for f in FEATURES], filled=True, rounded=True,
          impurity=False, precision=2, fontsize=8, ax=ax, proportion=True)
ax.set_title(f"Global surrogate: decision-tree regressor (depth {DEPTH}, first 3 levels shown) imitating LightGBM probabilities")
fig.tight_layout(); fig.savefig(OUT / "surrogate_tree.png", dpi=150); plt.close(fig)
