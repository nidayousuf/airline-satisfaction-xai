"""Train, tune and compare models; save the chosen model and experiment records.

Run from the project root:  python src/train.py

Leakage controls
- The Kaggle test.csv is the held-out test set; it is only used once, at the very end.
- Imputation and scaling sit inside sklearn Pipelines, so in every CV fold they are
  fitted on that fold's training part only.
- Hyperparameters are chosen on cross-validation of the training data only.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ARTIFACTS, EXPERIMENTS, FEATURES, RANDOM_STATE, ROOT,  # noqa: E402
                    clean, load_raw)

FIGS = ROOT / "reports" / "figures"
CV_FOLDS = 3
N_JOBS = -1


def imputer():
    # Only Arrival Delay has missing values; median is learned inside each CV fold.
    return SimpleImputer(strategy="median")


SEARCHES = {
    "logistic_regression": (
        Pipeline([("impute", imputer()), ("scale", StandardScaler()),
                  ("model", LogisticRegression(max_iter=3000))]),
        {"model__C": loguniform(1e-3, 1e2)},
        10,
    ),
    "random_forest": (
        Pipeline([("impute", imputer()),
                  ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=N_JOBS))]),
        {"model__n_estimators": randint(150, 351),
         "model__max_depth": [None, 12, 20, 30],
         "model__min_samples_leaf": randint(1, 6),
         "model__max_features": ["sqrt", 0.3, 0.5],
         "model__max_samples": [0.5, 0.7, None]},
        8,
    ),
    "xgboost": (
        Pipeline([("impute", imputer()),
                  ("model", XGBClassifier(tree_method="hist", eval_metric="logloss",
                                          random_state=RANDOM_STATE, n_jobs=N_JOBS))]),
        {"model__n_estimators": randint(200, 801),
         "model__learning_rate": loguniform(0.02, 0.2),
         "model__max_depth": randint(3, 11),
         "model__subsample": uniform(0.6, 0.4),
         "model__colsample_bytree": uniform(0.5, 0.5),
         "model__min_child_weight": randint(1, 11),
         "model__reg_lambda": loguniform(1e-2, 10)},
        20,
    ),
    "lightgbm": (
        Pipeline([("impute", imputer()),
                  ("model", LGBMClassifier(random_state=RANDOM_STATE, n_jobs=N_JOBS, verbose=-1))]),
        {"model__n_estimators": randint(200, 801),
         "model__learning_rate": loguniform(0.02, 0.2),
         "model__num_leaves": randint(15, 128),
         "model__max_depth": [-1, 6, 10, 15],
         "model__min_child_samples": randint(10, 80),
         "model__subsample": uniform(0.6, 0.4),
         "model__subsample_freq": [1],
         "model__colsample_bytree": uniform(0.5, 0.5),
         "model__reg_lambda": loguniform(1e-2, 10)},
        20,
    ),
}
BLACK_BOX = ["random_forest", "xgboost", "lightgbm"]


def test_metrics(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "log_loss": log_loss(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
    }


def main():
    for d in (ARTIFACTS, EXPERIMENTS, FIGS):
        d.mkdir(parents=True, exist_ok=True)

    X_train, y_train = clean(load_raw("train"))
    X_test, y_test = clean(load_raw("test"))
    print(f"train {X_train.shape}, test {X_test.shape}, positive rate {y_train.mean():.3f}")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted, probas = [], {}, {}

    for name, (pipe, space, n_iter) in SEARCHES.items():
        t0 = time.time()
        search = RandomizedSearchCV(pipe, space, n_iter=n_iter, cv=cv, n_jobs=1,
                                    scoring={"roc_auc": "roc_auc", "accuracy": "accuracy",
                                             "f1": "f1", "neg_log_loss": "neg_log_loss"},
                                    refit="roc_auc", random_state=RANDOM_STATE,
                                    return_train_score=True, verbose=0)
        search.fit(X_train, y_train)
        minutes = (time.time() - t0) / 60

        # Experiment record: every configuration tried, with CV scores
        res = pd.DataFrame(search.cv_results_)
        keep = [c for c in res.columns if c.startswith("param_") or c.startswith("mean_")
                or c.startswith("std_") or c.startswith("rank_")]
        res[keep].sort_values("rank_test_roc_auc").to_csv(
            EXPERIMENTS / f"tuning_{name}.csv", index=False)

        best = search.best_index_
        proba = search.best_estimator_.predict_proba(X_test)[:, 1]
        fitted[name], probas[name] = search.best_estimator_, proba
        row = {
            "model": name,
            "cv_roc_auc_mean": res.loc[best, "mean_test_roc_auc"],
            "cv_roc_auc_std": res.loc[best, "std_test_roc_auc"],
            "cv_accuracy_mean": res.loc[best, "mean_test_accuracy"],
            "cv_f1_mean": res.loc[best, "mean_test_f1"],
            "cv_train_roc_auc": res.loc[best, "mean_train_roc_auc"],
            "n_configs_tried": n_iter,
            "search_minutes": round(minutes, 2),
            "best_params": json.dumps({k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                                       for k, v in search.best_params_.items()}),
        }
        row.update({f"test_{k}": v for k, v in test_metrics(y_test, proba).items()})
        rows.append(row)
        print(f"{name:20s} CV AUC {row['cv_roc_auc_mean']:.4f} ± {row['cv_roc_auc_std']:.4f} | "
              f"test AUC {row['test_roc_auc']:.4f} acc {row['test_accuracy']:.4f} | {minutes:.1f} min",
              flush=True)

    comp = pd.DataFrame(rows)
    comp.to_csv(EXPERIMENTS / "model_comparison.csv", index=False)

    # Final model = black-box model with the best *cross-validation* AUC (not test AUC)
    bb = comp[comp.model.isin(BLACK_BOX)].sort_values("cv_roc_auc_mean", ascending=False)
    final_name = bb.iloc[0].model
    final = fitted[final_name]
    print(f"\nSelected final model (best CV ROC-AUC among black-box models): {final_name}")

    # --- Figures -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_test, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves on held-out test set")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGS / "roc_curves.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, name in zip(axes, ["logistic_regression", final_name]):
        cm = confusion_matrix(y_test, (probas[name] >= 0.5).astype(int))
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Dissatisfied", "Satisfied"],
               yticklabels=["Dissatisfied", "Satisfied"], xlabel="Predicted", ylabel="Actual", title=name)
    fig.tight_layout(); fig.savefig(FIGS / "confusion_matrices.png", dpi=150); plt.close(fig)

    # Interpretable baseline: standardized LR coefficients (built-in interpretability)
    lr = fitted["logistic_regression"].named_steps["model"]
    coefs = pd.Series(lr.coef_[0], index=FEATURES).sort_values()
    coefs.to_csv(EXPERIMENTS / "logistic_regression_coefficients.csv", header=["std_coef"])
    fig, ax = plt.subplots(figsize=(6, 6))
    coefs.plot.barh(ax=ax, color=np.where(coefs > 0, "#2a9d8f", "#e76f51"))
    ax.set(title="Logistic regression: standardized coefficients", xlabel="Effect on log-odds of 'satisfied'")
    fig.tight_layout(); fig.savefig(FIGS / "lr_coefficients.png", dpi=150); plt.close(fig)

    # --- Artifacts -----------------------------------------------------------
    joblib.dump(final, ARTIFACTS / "model.joblib")
    joblib.dump(fitted["logistic_regression"], ARTIFACTS / "baseline_lr.joblib")
    meta = {
        "final_model": final_name,
        "features": FEATURES,
        "target": "satisfied (1) vs neutral or dissatisfied (0)",
        "test_metrics": {k: float(v) for k, v in test_metrics(y_test, final.predict_proba(X_test)[:, 1]).items()},
        "cv_folds": CV_FOLDS,
        "random_state": RANDOM_STATE,
    }
    (ARTIFACTS / "model_meta.json").write_text(json.dumps(meta, indent=2))
    print("Saved artifacts to", ARTIFACTS)


if __name__ == "__main__":
    main()
