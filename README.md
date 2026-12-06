# MediAssist AI

Explainable multi-disease risk prediction (Diabetes, Heart Disease, CKD) with
ML models, SHAP explanations and clinician/patient summaries.

## Project structure

```
mediassist_ai/
├── data/raw/                 # UCI datasets
├── models/                   # fitted pipelines, metadata, train/test splits
├── reports/                  # model_comparison.json, SHAP plots
├── src/
│   ├── data_loading.py       # cleaning + deterministic feature engineering (nothing fitted)
│   ├── train_models.py       # leak-free training, CV model selection, bootstrap CIs
│   ├── explainability.py     # SHAP global + per-patient explanations
│   └── llm_summary.py        # clinician / patient summaries (template or real LLM)
├── app.py                    # Streamlit dashboard
└── requirements.txt
```

## Run

```bash
pip install -r requirements.txt
python src/train_models.py      # trains, selects, saves models + reports
python src/explainability.py    # SHAP plots
python -m streamlit run app.py  # dashboard at http://localhost:8501
```

## Evaluation protocol (leak-free)

1. Stratified 80/20 train/test split **before** any preprocessing is fitted.
2. Imputation lives inside a scikit-learn `Pipeline`, fitted on training folds only.
3. Hyperparameters and the best model are chosen by 5-fold CV ROC-AUC on the **training set only**.
4. The test set is used once for reporting, with 95% bootstrap confidence intervals (1000 resamples).

## Current results (held-out test set)

| Disease | Selected model (by CV) | Train/Test | Test ROC-AUC [95% CI] | F1 |
|---|---|---|---|---|
| Diabetes | RandomForest | 614/154 | 0.807 [0.728-0.872] | 0.547 |
| Heart Disease | XGBoost | 242/61 | 0.891 [0.804-0.961] | 0.833 |
| Chronic Kidney Disease | XGBoost | 320/80 | 0.970 [0.901-1.000] | 0.980 |

Test sets are small (61-154 patients), so confidence intervals are wide. Differences
between models are generally within the CIs and should not be over-interpreted.

## Known limitations (state these in the paper)

- Small, public benchmark datasets; no external validation yet.
- SHAP scales differ by model type (Random Forest: probability space, XGBoost/LightGBM:
  log-odds), so compare explanations across models by rank, not raw magnitude.
- `template` summary mode is rule-based, not an LLM. Report which mode produced any results.
- Research prototype, not a medical device.

## Research roadmap

1. Real-LLM summaries for all test patients + automatic **faithfulness check** against SHAP top features
2. LIME baseline and cross-model **explanation stability** (rank correlation)
3. Calibration curves, fairness checks by sex/age, external validation dataset
4. Small clinician pilot study (SUS questionnaire)
5. Write-up
