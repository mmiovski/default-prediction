# Statistical Learning Project — Fall 2026

Predict default from ten anonymized predictors. Start with [METHODOLOGY.md](METHODOLOGY.md) for the methodology. The three input CSVs are in `data/`.

| Order | Script | Result |
|---|---|---|
| 1 | `analyze.py` | Initial comparison of logistic regression, KNN, and XGBoost in `results/01_model_comparison/`. |
| 2 | `tune_xgboost.py` | Wider tree search and baseline verification in `results/02_xgboost_tuning/`. |
| 3 | `explore_defaults.py` | Exploratory tables, chart, and feature comparisons in `results/03_default_exploration/`. |
| 4 | `advanced_xgb.py` | Group-specific features and three advanced model families in `results/04_advanced_models/`. |
| 5 | `repeat_advanced_cv.py` | Repeat validation of the three advanced candidates in the same folder. |
| 6 | `compact_xgb.py` | Compact XGBoost search, selected settings, and repeat scores in the same folder. |
| 7 | `submit.py` | Final fitted model in the advanced results folder and predictions in `solution.csv`. |

The verified environment uses Python 3.12.1. Install the listed packages with `python -m pip install -r requirements.txt`.

To reproduce a stage, run its script with Python after its inputs have been generated, for example `python analyze.py`. The saved CSVs can be reviewed directly.
