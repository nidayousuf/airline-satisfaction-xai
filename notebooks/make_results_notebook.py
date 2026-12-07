"""Builds and executes notebooks/02_model_results.ipynb. Run from project root: python notebooks/make_results_notebook.py"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# 02 — Model results: CV AUC, Test AUC, Test Accuracy\n"
       "Part A reads the experiment records written by `src/train.py`. "
       "Part B reloads the **saved** models and recomputes the test metrics live, so the numbers can be checked without retraining."),
    code("import sys, json, pandas as pd, joblib\n"
         "sys.path.insert(0, '../src')\n"
         "from common import load_raw, clean, ARTIFACTS, EXPERIMENTS\n"
         "from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score, confusion_matrix\n"
         "pd.set_option('display.precision', 4)"),
    md("## A. Comparison of all four models (from `experiments/model_comparison.csv`)\n"
       "- **CV AUC** = mean ROC-AUC over 3 cross-validation folds of the training data (used to choose the model)\n"
       "- **Test AUC / Test Accuracy** = performance on the untouched Kaggle test set (25,976 passengers)"),
    code("comp = pd.read_csv(EXPERIMENTS / 'model_comparison.csv')\n"
         "table = comp[['model','cv_roc_auc_mean','cv_roc_auc_std','test_roc_auc','test_accuracy','test_precision','test_recall','test_f1']]\n"
         "table.columns = ['Model','CV AUC','CV AUC std','Test AUC','Test Accuracy','Precision','Recall','F1']\n"
         "table.sort_values('CV AUC', ascending=False).reset_index(drop=True)"),
    md("### Best hyperparameters found for each model"),
    code("for _, r in comp.iterrows():\n"
         "    print(f\"{r.model:20s}\", json.loads(r.best_params))"),
    md("### Every configuration tried during tuning (example: LightGBM, top 5 by CV AUC)"),
    code("pd.read_csv(EXPERIMENTS / 'tuning_lightgbm.csv').filter(regex='param_|mean_test_roc_auc|std_test_roc_auc|rank_test_roc_auc').head()"),
    md("## B. Live check: reload saved models and score the test set"),
    code("X_test, y_test = clean(load_raw('test'))\n"
         "models = {'Logistic Regression (baseline)': joblib.load(ARTIFACTS / 'baseline_lr.joblib'),\n"
         "          'LightGBM (final)': joblib.load(ARTIFACTS / 'model.joblib')}\n"
         "rows = []\n"
         "for name, m in models.items():\n"
         "    p = m.predict_proba(X_test)[:, 1]; pred = (p >= 0.5).astype(int)\n"
         "    rows.append({'Model': name, 'Test AUC': roc_auc_score(y_test, p), 'Test Accuracy': accuracy_score(y_test, pred),\n"
         "                 'Precision': precision_score(y_test, pred), 'Recall': recall_score(y_test, pred), 'F1': f1_score(y_test, pred),\n"
         "                 'Wrong predictions': int((pred != y_test).sum())})\n"
         "live = pd.DataFrame(rows); live"),
    md("### Confusion matrix of the final model (threshold 0.5)"),
    code("pred = (models['LightGBM (final)'].predict_proba(X_test)[:, 1] >= 0.5).astype(int)\n"
         "pd.DataFrame(confusion_matrix(y_test, pred), index=['Actual: Dissatisfied','Actual: Satisfied'],\n"
         "             columns=['Predicted: Dissatisfied','Predicted: Satisfied'])"),
    md("## C. Accuracy vs interpretability"),
    code("lr, lgb = live.iloc[0], live.iloc[1]\n"
         "print(f\"Accuracy gain: {lgb['Test Accuracy']-lr['Test Accuracy']:.3%} points\")\n"
         "print(f\"Error rate: {1-lr['Test Accuracy']:.2%} -> {1-lgb['Test Accuracy']:.2%} \"\n"
         "      f\"({1-(1-lgb['Test Accuracy'])/(1-lr['Test Accuracy']):.0%} fewer errors)\")\n"
         "print(f\"Wrong predictions on {len(y_test):,} test passengers: {lr['Wrong predictions']:,} -> {lgb['Wrong predictions']:,}\")"),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
here = Path(__file__).resolve().parent
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(here)}})
nbf.write(nb, here / "02_model_results.ipynb")
print("wrote", here / "02_model_results.ipynb")
