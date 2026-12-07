"""Part 3: evaluate the explanation pipeline on random held-out test observations.

Run from project root:  python src/evaluate_explanations.py [--n 50]
Outputs go to experiments/explanations/.
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DISPLAY, EXPERIMENTS, FEATURES, RANDOM_STATE, clean, load_raw  # noqa: E402
from explain import (explain_one, impute, lime_explain, load_explainers, load_model,  # noqa: E402
                     make_predict_fn)

OUT = EXPERIMENTS / "explanations"


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["lime_fidelity_r2", "lime_abs_gap", "shap_abs_error", "top3_agreement", "directional_agreement"]
    return df[cols].agg(["mean", "median", "std", "min", "max", "count"]).T.round(6)


def main(n: int):
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_model()
    shap_exp, lime_exp = load_explainers()
    X_test, y_test = clean(load_raw("test"))

    idx = X_test.sample(n=n, random_state=RANDOM_STATE).index
    rows, details = [], {}
    for k, i in enumerate(idx):
        x = impute(model, X_test.loc[[i]])
        r = explain_one(model, shap_exp, lime_exp, x)
        a = r["agree"]
        rows.append({
            "test_index": int(i), "actual": int(y_test[i]), "model_pred": r["model_pred"],
            "lime_fidelity_r2": r["lime"]["fidelity_r2"], "lime_surrogate_pred": r["lime"]["surrogate_pred"],
            "lime_abs_gap": abs(r["lime"]["surrogate_pred"] - r["model_pred"]),
            "shap_base": r["shap"]["base_value"], "shap_reconstructed": r["shap"]["reconstructed"],
            "shap_abs_error": r["shap"]["abs_error"],
            "top3_agreement": a["topk_agreement"], "directional_agreement": a["directional_agreement"],
            "lime_top3": "|".join(a["lime_top"]), "shap_top3": "|".join(a["shap_top"]),
        })
        details[int(i)] = {"x": x.iloc[0].to_dict(), "lime": r["lime"]["weights"].to_dict(),
                           "lime_rules": r["lime"]["rules"], "shap": r["shap"]["values"].to_dict()}
        print(f"{k+1:2d}/{n} idx={i} p={r['model_pred']:.3f} R2={r['lime']['fidelity_r2']:.3f} "
              f"agree={a['topk_agreement']:.2f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_observation.csv", index=False)
    summ = summarize(df)
    summ.to_csv(OUT / "summary_all.csv")
    summarize(df.head(30)).to_csv(OUT / "summary_first30.csv")   # assignment text mentions both 30 and 50
    print("\nSummary (all):\n", summ)

    # ---- representative cases ------------------------------------------------
    full = df[df.top3_agreement == 1.0]
    case_high = (full if len(full) else df).sort_values("lime_fidelity_r2", ascending=False).iloc[0]
    case_low = df.sort_values("lime_fidelity_r2").iloc[0]
    case_dis = df.sort_values(["top3_agreement", "directional_agreement", "lime_fidelity_r2"],
                              na_position="first").iloc[0]
    cases = {"1_high_fidelity_strong_agreement": case_high, "2_low_fidelity": case_low,
             "3_lime_shap_disagreement": case_dis}
    case_tables = {}
    for name, row in cases.items():
        d = details[int(row.test_index)]
        t = pd.DataFrame({"feature": [DISPLAY[f] for f in FEATURES], "value": [d["x"][f] for f in FEATURES],
                          "lime_weight": [d["lime"][f] for f in FEATURES], "lime_rule": [d["lime_rules"].get(f, "") for f in FEATURES],
                          "shap_value": [d["shap"][f] for f in FEATURES]})
        t["lime_rank"] = t.lime_weight.abs().rank(ascending=False).astype(int)
        t["shap_rank"] = t.shap_value.abs().rank(ascending=False).astype(int)
        t = t.sort_values("shap_rank")
        t.to_csv(OUT / f"case_{name}.csv", index=False)
        case_tables[name] = {"summary": row.to_dict(), "top_features": t.head(6).to_dict("records")}
        plot_case(t, name, row)
    (OUT / "cases.json").write_text(json.dumps(case_tables, indent=2, default=float))

    # ---- seed stability ------------------------------------------------------
    seed_idx = int(case_high.test_index)
    x = impute(model, X_test.loc[[seed_idx]])
    pf = make_predict_fn(model)
    seed_rows, tops = [], {}
    for seed in range(5):
        li = lime_explain(lime_exp, pf, x, seed=seed)
        w = li["weights"]
        top5 = list(w.abs().sort_values(ascending=False).index[:5])
        tops[seed] = top5
        seed_rows.append({"seed": seed, "fidelity_r2": li["fidelity_r2"], "surrogate_pred": li["surrogate_pred"],
                          **{f"rank{j+1}": DISPLAY[f] for j, f in enumerate(top5)},
                          **{f"w_{f}": w[f] for f in FEATURES}})
    sdf = pd.DataFrame(seed_rows)
    sdf.to_csv(OUT / "seed_stability.csv", index=False)
    freq = pd.Series([f for t in tops.values() for f in t]).map(DISPLAY).value_counts().rename("times_in_top5_of_5")
    freq.to_csv(OUT / "seed_stability_top5_frequency.csv")
    jacc = [len(set(tops[a]) & set(tops[b])) / len(set(tops[a]) | set(tops[b])) for a, b in combinations(tops, 2)]
    top3_same = all(set(t[:3]) == set(tops[0][:3]) for t in tops.values())
    wcols = [f"w_{f}" for f in FEATURES]
    wstats = sdf[wcols].agg(["mean", "std"]).T
    wstats.index = [DISPLAY[c[2:]] for c in wstats.index]
    wstats["cv_abs"] = (wstats["std"] / wstats["mean"].abs()).round(3)
    wstats.sort_values("mean", key=abs, ascending=False).to_csv(OUT / "seed_stability_weights.csv")
    stab = {"test_index": seed_idx, "mean_pairwise_jaccard_top5": float(np.mean(jacc)),
            "top3_set_identical_across_seeds": bool(top3_same),
            "fidelity_mean": float(sdf.fidelity_r2.mean()), "fidelity_std": float(sdf.fidelity_r2.std())}
    (OUT / "seed_stability_summary.json").write_text(json.dumps(stab, indent=2))
    print("\nSeed stability:", stab, "\n", freq)

    # ---- summary figure ------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].hist(df.lime_fidelity_r2, bins=15, color="#457b9d"); axes[0].set(title="LIME local fidelity (R²)", xlabel="R²")
    axes[1].hist(df.shap_abs_error, bins=15, color="#2a9d8f"); axes[1].set(title="SHAP |reconstruction error|", xlabel="probability units")
    df.top3_agreement.value_counts().sort_index().plot.bar(ax=axes[2], color="#e9c46a", rot=0)
    axes[2].set(title="Top-3 agreement (LIME vs SHAP)", xlabel="share of top-3 in common")
    fig.tight_layout(); fig.savefig(OUT / "explanation_metrics.png", dpi=150); plt.close(fig)


def plot_case(t: pd.DataFrame, name: str, row):
    top = t.head(8).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, col, title in [(axes[0], "lime_weight", "LIME weight"), (axes[1], "shap_value", "SHAP value")]:
        ax.barh(top.feature, top[col], color=np.where(top[col] > 0, "#2a9d8f", "#e76f51"))
        ax.axvline(0, color="k", lw=0.6); ax.set_title(title)
    fig.suptitle(f"{name}  (p={row.model_pred:.2f}, R²={row.lime_fidelity_r2:.2f}, top-3 agreement={row.top3_agreement:.2f})", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / f"case_{name}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    main(ap.parse_args().n)
