# SkyVoice: Explainable Airline Passenger Satisfaction

A Streamlit web app that predicts whether an airline passenger is **satisfied** or **neutral/dissatisfied** from their trip details and 14 service ratings, explains each prediction with **LIME** and **SHAP**, reports explanation diagnostics, and turns the explanation into **what-if recommendations** for the airline.

- **Live app:** _add your Streamlit Cloud link here_
- **Dataset:** [Kaggle: Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) (129,880 passengers, 22 input features)
- **Final model:** LightGBM (test ROC-AUC 0.996, accuracy 96.5%); interpretable baseline: logistic regression (ROC-AUC 0.926, accuracy 87.1%)

## Project structure

```
app.py                         Streamlit app (loads saved artifacts only, never retrains)
src/common.py                  feature lists, deterministic cleaning and encoding
src/train.py                   tuning (RandomizedSearchCV, 3-fold CV), test evaluation, saves the model
src/explain.py                 LIME + SHAP + diagnostics + agreement + recommendations; builds explainer artifacts
src/build_app_assets.py        demo passengers + global SHAP importance for the app
src/evaluate_explanations.py   evaluation on 50 random test rows, 3 case studies, LIME seed stability
notebooks/01_eda.ipynb         exploratory data analysis
notebooks/02_model_results.ipynb   CV AUC / test AUC / accuracy, with a live re-check of the saved models
artifacts/                     model.joblib, baseline_lr.joblib, shap_explainer.pkl, lime_explainer.pkl,
                               model_meta.json, demo_passengers.csv, global_importance.csv
experiments/                   tuning_<model>.csv (every configuration tried), model_comparison.csv, train_log.txt,
                               explanations/ (per-observation metrics, summaries, cases, seed stability)
reports/figures/               EDA and model figures
static/background.mp4          optional background video (not included, see below)
.streamlit/config.toml         theme + static file serving for the video
```

## Run the app locally

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

The browser opens at http://localhost:8501. The app needs only the files in `artifacts/`; the Kaggle CSVs are **not** required to run it.

### Background video (optional)

Download a free stock clip (for example search *airplane*, *airplane window clouds* or *flight attendant cabin* on [Pexels](https://www.pexels.com/videos/) or [Pixabay](https://pixabay.com/videos/)), keep it short (720p, under ~8 MB), and save it as `static/background.mp4`. Without it the app shows an animated sky. The video plays on the welcome and survey screens; results use a calm background so the charts stay readable. It can be switched off in the sidebar.

## Reproduce the whole pipeline

Put Kaggle's `train.csv` and `test.csv` in `data/`, then:

```bash
python notebooks/make_eda_notebook.py     # EDA notebook (~1 min)
python src/train.py                       # tuning + model artifacts (~17 min on 2 CPU cores)
python src/explain.py                     # build and save SHAP/LIME explainers
python src/build_app_assets.py            # demo passengers + global importance (~1.5 min)
python src/evaluate_explanations.py       # explanation evaluation (~20 s)
python notebooks/make_results_notebook.py # model results notebook
```

All randomness uses `random_state = 42`.

## Deploy on Streamlit Community Cloud

1. Push this folder to a **public GitHub repository** (the `.gitignore` already excludes the Kaggle CSVs; artifacts are small enough to commit).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, click **Create app → Deploy a public app from GitHub**.
3. Choose the repository, branch `main`, main file `app.py`.
4. Under **Advanced settings**, set **Python version 3.13** (it must match the version used to save the artifacts).
5. Click **Deploy**. The first build installs `requirements.txt` and takes a few minutes.

## Design decisions

**Leakage control.** Kaggle's `test.csv` is the held-out test set and is used only once, for final evaluation. Median imputation (Arrival Delay) and scaling sit inside sklearn Pipelines, so they are fitted on each CV fold's training part. Categorical encodings are fixed mappings. The final model is chosen by cross-validation ROC-AUC, not by test score.

**Explanations on the same output and features.** LIME and SHAP both explain P(Satisfied) on the **probability** scale. SHAP uses interventional TreeSHAP with `model_output="probability"` and 100 background passengers, so baseline + Σ SHAP reproduces the model output (error about 1e-9). Categoricals are integer-coded, not one-hot, so both methods map 1:1 to the 22 original inputs.

**Diagnostics in the app.** LIME local weighted R², the black-box prediction and the surrogate prediction; SHAP baseline, reconstructed output and absolute reconstruction error; top-3 agreement (|shared| / 3) and directional agreement on the shared features.

**Recommendations.** For each low-rated service whose SHAP value is negative, the app raises it to a target rating (default 4) and re-predicts; services are ranked by the gain. Only services the airline can change are considered. These are model-based what-if estimates, not causal effects.

## AI tools

Claude (Anthropic) was used to help write code, notebooks and documentation; all results were run and checked by the author.
