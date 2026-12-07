"""Builds and executes notebooks/01_eda.ipynb. Run from project root: python notebooks/make_eda_notebook.py"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# 01 — Exploratory Data Analysis: Airline Passenger Satisfaction\n"
       "Dataset: Kaggle *Airline Passenger Satisfaction* (teejmahal20). Goal: predict whether a passenger is "
       "**satisfied** or **neutral/dissatisfied** from their profile, trip details and 14 service ratings, "
       "and explain *which* factors drive each prediction."),
    code("import sys, pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns\n"
         "sys.path.insert(0, '../src')\n"
         "from common import load_raw, clean, RATINGS, DELAYS, PROFILE, FEATURES, DISPLAY\n"
         "sns.set_theme(style='whitegrid'); FIG = '../reports/figures/'\n"
         "raw_train, raw_test = load_raw('train'), load_raw('test')\n"
         "print('train', raw_train.shape, '| test', raw_test.shape, '| total', len(raw_train)+len(raw_test))\n"
         "raw_train.head()"),
    md("## 1. Structure and data types\n`Unnamed: 0` is a saved index and `id` is a passenger ID: both are dropped. "
       "That leaves **22 input features**: 4 categorical, 2 numeric profile fields, 14 ordinal ratings (0–5) and 2 delay columns."),
    code("raw_train.dtypes.value_counts(), raw_train.drop(columns=['Unnamed: 0','id']).nunique().sort_values()"),
    md("## 2. Missing values and duplicates"),
    code("print(pd.concat([raw_train.isna().sum(), raw_test.isna().sum()], axis=1, keys=['train','test']).query('train>0 or test>0'))\n"
         "print('duplicate ids across files:', len(set(raw_train.id) & set(raw_test.id)))\n"
         "print('duplicate rows (train, ignoring id):', raw_train.drop(columns=['Unnamed: 0','id']).duplicated().sum())"),
    md("Only **Arrival Delay** has missing values (~0.3%). They are imputed with the median **inside the model pipeline**, "
       "so the median is learned from training folds only (no leakage). There is no overlap between the train and test files."),
    md("## 3. Target balance"),
    code("ax = raw_train.satisfaction.value_counts(normalize=True).plot.bar(color=['#e76f51','#2a9d8f'], rot=0)\n"
         "ax.set(title='Target distribution (train)', ylabel='share'); plt.tight_layout(); plt.savefig(FIG+'target_balance.png', dpi=150)\n"
         "raw_train.satisfaction.value_counts(normalize=True).round(3)"),
    md("Classes are moderately imbalanced (56% / 44%) — not severe, so no resampling is needed. ROC-AUC is used as the main metric, "
       "with accuracy, precision, recall and F1 reported too."),
    md("## 4. Rating value 0 = \"Not applicable\"\nSurvey ratings run 1–5; **0 means the passenger did not use / rate that service**. "
       "It is *not* the worst score. The table shows how often it appears:"),
    code("(raw_train[[DISPLAY[r] for r in RATINGS]] == 0).mean().mul(100).round(2).sort_values(ascending=False).rename('% zero').to_frame()"),
    md("Zeros are rare (≤5%) and concentrated in wifi, time convenience, online booking and online boarding. "
       "Tree models can split 0 off as its own group, so it is kept as a distinct value; the app offers an explicit \"N/A\" option. "
       "For the linear baseline 0 is treated as the lowest value, which is a known limitation of that model."),
    md("## 5. Numeric features"),
    code("raw_train[['Age','Flight Distance','Departure Delay in Minutes','Arrival Delay in Minutes']].describe().round(1)"),
    code("fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))\n"
         "for ax, c in zip(axes, ['Age','Flight Distance','Departure Delay in Minutes','Arrival Delay in Minutes']):\n"
         "    sns.histplot(data=raw_train, x=c, hue='satisfaction', bins=40, ax=ax, element='step', stat='density', common_norm=False)\n"
         "    if 'Delay' in c: ax.set_xlim(0, 200)\n"
         "plt.tight_layout(); plt.savefig(FIG+'numeric_distributions.png', dpi=150)"),
    md("Delays are heavily right-skewed (most flights 0 minutes, a long tail up to ~1,600). Tree models are insensitive to skew, so no transform is applied; "
       "the linear baseline gets standardization. Satisfied passengers tend to fly **longer distances** and are slightly older."),
    md("## 6. Categorical features vs satisfaction"),
    code("fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))\n"
         "for ax, c in zip(axes, ['Gender','Customer Type','Type of Travel','Class']):\n"
         "    (raw_train.groupby(c).satisfaction.apply(lambda s: (s=='satisfied').mean())).plot.bar(ax=ax, rot=0, color='#2a9d8f')\n"
         "    ax.set(title=c, ylabel='% satisfied', ylim=(0,1))\n"
         "plt.tight_layout(); plt.savefig(FIG+'categorical_vs_target.png', dpi=150)"),
    md("**Class** and **Type of travel** separate the classes strongly: business-class and business travellers are far more often satisfied. "
       "Gender shows almost no difference."),
    md("## 7. Service ratings vs satisfaction"),
    code("rate = pd.DataFrame({DISPLAY[r]: raw_train.groupby(DISPLAY[r]).satisfaction.apply(lambda s: (s=='satisfied').mean()) for r in RATINGS}).T\n"
         "plt.figure(figsize=(8, 7)); sns.heatmap(rate, annot=True, fmt='.2f', cmap='RdYlGn', cbar_kws={'label':'% satisfied'})\n"
         "plt.title('Share satisfied by rating value (0 = N/A)'); plt.xlabel('rating'); plt.tight_layout(); plt.savefig(FIG+'ratings_vs_target.png', dpi=150)"),
    md("Not all services matter equally. **Online boarding** and **Inflight wifi** jump sharply from low to high satisfaction, while "
       "**Food and drink** or **Gate location** change much less. Wifi = 5 gives ~99% satisfied, and wifi = 0 (N/A) also has a very high rate — "
       "another reason not to treat 0 as \"worst\". This motivates a model that learns the weight of each service rather than a simple average."),
    md("## 8. Correlations"),
    code("X, y = clean(raw_train)\n"
         "corr = X.assign(satisfied=y).corr()\n"
         "plt.figure(figsize=(12, 10)); sns.heatmap(corr, cmap='coolwarm', center=0, square=True, cbar_kws={'shrink':.6})\n"
         "plt.title('Correlation matrix (encoded features)'); plt.tight_layout(); plt.savefig(FIG+'correlation_matrix.png', dpi=150)\n"
         "pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().sort_values(key=abs, ascending=False)\n"
         "pairs.head(10).round(3)"),
    md("**Departure and Arrival delay are almost the same signal (r ≈ 0.96).** Some service ratings also move together "
       "(e.g. wifi ↔ online booking, entertainment ↔ seat comfort / cleanliness). Correlated features matter for explanations: "
       "LIME and SHAP may split credit between them differently, which is examined in the explanation evaluation. "
       "Both delay columns are kept because they carry slightly different information and the app asks for both."),
    md("## 9. Summary of preprocessing decisions\n"
       "| Issue | Decision | Where |\n|---|---|---|\n"
       "| `Unnamed: 0`, `id` | dropped (index / identifier) | `clean()` |\n"
       "| 4 categoricals | fixed binary / ordinal codes (Class: Eco < Eco Plus < Business) — no one-hot, so explanations map 1:1 to inputs | `clean()` |\n"
       "| Arrival Delay missing | median imputation, fitted per CV fold | model Pipeline |\n"
       "| Rating 0 (N/A) | kept as a distinct value | — |\n"
       "| Skewed delays | no transform for trees; standardization for logistic regression | model Pipeline |\n"
       "| Train / test | Kaggle `test.csv` is the untouched held-out set; tuning uses CV on `train.csv` only | `train.py` |\n\n"
       f"Final feature count: **22** (n = 129,880 total observations)."),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
here = Path(__file__).resolve().parent
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(here)}})
nbf.write(nb, here / "01_eda.ipynb")
print("wrote", here / "01_eda.ipynb")
