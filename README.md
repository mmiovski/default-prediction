# STAT 5610 Statistical Learning Final Project Fall 2026

This project predicts default from ten anonymized predictors. See [METHODOLOGY.md](METHODOLOGY.md) for the analysis and `data/` for the three input CSVs.

| Order | Script | Result |
|---|---|---|
| 1 | `analyze.py` | Initial comparison of logistic regression, KNN, and XGBoost in `results/01_model_comparison/` |
| 2 | `tune_xgboost.py` | Wider tree search and baseline verification in `results/02_xgboost_tuning/` |
| 3 | `explore_defaults.py` | Exploratory tables, chart, and feature comparisons in `results/03_default_exploration/` |
| 4 | `advanced_xgb.py` | Features tailored to each group and three advanced model families in `results/04_advanced_models/` |
| 5 | `repeat_advanced_cv.py` | Repeat validation of the three advanced candidates in the same folder |
| 6 | `compact_xgb.py` | Compact XGBoost search, selected settings, and repeat scores in the same folder |
| 7 | `submit.py` | Final fitted model in the advanced results folder and predictions in `solution.csv` |

To reproduce a stage, run its script with Python after its inputs have been generated, for example `python analyze.py`. The saved CSVs can be reviewed directly.
