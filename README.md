# ✈️ SkyVoice: Explainable Airline Passenger Satisfaction

A Streamlit web app where a passenger rates their flight and the airline team sees **whether the passenger is likely satisfied**, **why** (LIME and SHAP explanations with diagnostics) and **what to fix first** (what-if recommendations).

- **Live app:** https://airline-satisfaction-mlops-project.streamlit.app/
- **Repository:** https://github.com/nidayousuf/airline-satisfaction-xai
- **Dataset:** [Kaggle: Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) (129,880 passengers, 22 input features, binary target)
- **Final model:** LightGBM (test ROC-AUC 0.996, accuracy 96.5%)
- **Interpretable baseline:** logistic regression (test ROC-AUC 0.926, accuracy 87.1%)

> The free Streamlit server sleeps after a few days without visitors. If you see "This app has gone to sleep", click **Yes, get this app back up** and wait about a minute.

## Results at a glance

| Model | CV ROC-AUC (3-fold) | Test ROC-AUC | Test accuracy | Test F1 |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.9264 | 0.9255 | 87.1% | 0.850 |
| Random forest | 0.9941 | 0.9943 | 96.4% | 0.958 |
| XGBoost | 0.9953 | 0.9956 | 96.5% | 0.959 |
| **LightGBM (final)** | **0.9954** | 0.9955 | **96.5%** | **0.960** |

Explanation evaluation on 50 random held-out passengers: SHAP reconstruction error ≈ 1e-9, mean LIME local fidelity R² ≈ 0.50, mean top-3 agreement ≈ 0.57, directional agreement on shared features 1.00. The top-3 LIME features were identical across 5 random seeds.

## Using the app

1. **Welcome screen:** choose **Start the survey** to rate a flight yourself, or **Try a real passenger** to load a passenger from the held-out test set (their real answer is shown next to the prediction).
2. **Passenger survey:** enter trip details and rate 14 services from 1 to 5 stars, or N/A. Inputs are validated before prediction.
3. **Airline team view:** a gauge with the predicted probability, both class probabilities, and a plain-language summary (what works, what hurts, what to fix first). Tabs:

| Tab | What it shows |
|---|---|
| 🔍 Why? | SHAP waterfall and LIME weights for this passenger |
| 🧪 Diagnostics | LIME local weighted R², black-box vs surrogate prediction; SHAP baseline, reconstructed output, absolute reconstruction error; output scale |
| 🤝 LIME vs SHAP | Top-3 feature agreement, directional agreement, side-by-side ranking of all 22 features |
| 💡 Recommendations | Low-rated services that pull the prediction down, ranked by the gain from raising them to a target rating |
| 🎛️ What-if | Sliders that re-predict instantly when ratings or delays change |
| 📊 Airline insights | Global feature importance (mean \|SHAP\|) for all passengers, business class and economy |
| ✅ Model check | Runs the saved model on 10–300 real test passengers and compares with their actual answers |
| ℹ️ Limitations | What the explanations can and cannot tell you |

The sidebar has a background-video switch, the LIME random seed (to show LIME's stability), the recommendation target rating and a model card.

## Project structure

```
app.py                         Streamlit app (loads saved artifacts only, never retrains)
src/common.py                  feature lists, deterministic cleaning and encoding
src/train.py                   tuning (RandomizedSearchCV, 3-fold CV), test evaluation, saves the models
src/explain.py                 LIME + SHAP + diagnostics + agreement + recommendations; builds explainer artifacts
src/build_app_assets.py        demo passengers + global SHAP importance for the app
src/evaluate_explanations.py   evaluation on 50 random test rows, 3 case studies, LIME seed stability
notebooks/01_eda.ipynb         exploratory data analysis
notebooks/02_model_results.ipynb   CV AUC, test AUC and accuracy, with a live re-check of the saved models
notebooks/make_*.py            scripts that rebuild and execute the two notebooks
artifacts/                     model.joblib, baseline_lr.joblib, shap_explainer.pkl, lime_explainer.pkl,
                               model_meta.json, demo_passengers.csv, global_importance.csv
experiments/                   tuning_<model>.csv (every configuration tried), model_comparison.csv,
                               logistic_regression_coefficients.csv, train_log.txt
experiments/explanations/      per-observation metrics, summaries (all 50 and first 30), 3 case studies,
                               LIME seed-stability results
reports/figures/               EDA, model and app screenshots
static/background.mp4          background video (free stock footage)
.streamlit/config.toml         theme + static file serving for the video
requirements.txt               pinned dependencies
```

## Run the app locally

Requires **Python 3.13** (the version used to save the artifacts).

```bash
git clone https://github.com/nidayousuf/airline-satisfaction-xai.git
cd airline-satisfaction-xai
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. It needs only the files in `artifacts/`; the Kaggle CSVs are **not** required to run it.

## Reproduce the whole pipeline

Download `train.csv` and `test.csv` from Kaggle into `data/`, then run from the project root:

```bash
python notebooks/make_eda_notebook.py     # EDA notebook (~1 min)
python src/train.py                       # tuning + model artifacts (~17 min on 2 CPU cores)
python src/explain.py                     # build and save SHAP and LIME explainers
python src/build_app_assets.py            # demo passengers + global importance (~1.5 min)
python src/evaluate_explanations.py       # explanation evaluation (~20 s)
python notebooks/make_results_notebook.py # model results notebook
```

All randomness uses `random_state = 42`. Small differences in the last decimals are possible on other hardware or library builds.

## Deployment (Streamlit Community Cloud)

1. Code and artifacts are pushed to this public GitHub repository (Kaggle CSVs excluded).
2. On [share.streamlit.io](https://share.streamlit.io): **Create app → Deploy a public app from GitHub**, repository `nidayousuf/airline-satisfaction-xai`, branch `main`, main file `app.py`.
3. **Advanced settings → Python 3.13**, so the pickled model and explainers load with the same library versions they were saved with.
4. Streamlit installs `requirements.txt` and starts the app. On each request the app loads the cached artifacts with `@st.cache_resource`; it never retrains.

## Design decisions

**Leakage control.** Kaggle's `test.csv` is the held-out test set and is used only for final evaluation, the explanation evaluation and the app's demo passengers. Median imputation (Arrival Delay) and scaling sit inside sklearn Pipelines, so they are fitted on each CV fold's training part. Categorical encodings are fixed mappings. The final model is chosen by cross-validation ROC-AUC, not by test score.

**Explanations on the same output and features.** LIME and SHAP both explain P(Satisfied) on the **probability** scale. SHAP uses interventional TreeSHAP with `model_output="probability"` and 100 background passengers, so baseline + Σ SHAP reproduces the model output. Categoricals are integer-coded rather than one-hot encoded, so both methods map 1:1 to the 22 original inputs.

**Rating 0 = not applicable.** The survey uses 0 for "not applicable", not "worst". It is kept as a distinct value that tree models can split on; the app offers an explicit N/A option.

**Recommendations.** For each low-rated service whose SHAP value is negative, the app raises it to a target rating (default 4) and re-predicts; services are ranked by the gain. Only services the airline can change are considered. These are model-based what-if estimates, not causal effects.

## Limitations

- Ratings and the satisfaction label come from the same survey, so the model predicts the passenger's overall answer rather than future behaviour.
- LIME's linear surrogate fits poorly where the model is very confident (probabilities near 0 or 1) and cannot represent interactions such as a high wifi rating outweighing travel type; mean local fidelity is about 0.50.
- Explanations show how the model reacts to inputs, not proven causes. Correlated inputs (e.g. departure and arrival delay) can share or swap credit.
