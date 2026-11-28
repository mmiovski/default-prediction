"""Compare the three user-selected models"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parent
SEED = 42
CONTINUOUS = ["x1", "x2", "x3", "x6", "x7", "x8", "x9"]
CATEGORICAL = ["x5", "x10"]


def candidates():
    # Treat the three and four level codes as unordered for this comparison
    preprocess = ColumnTransformer([
        ("continuous", StandardScaler(), CONTINUOUS),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("binary", "passthrough", ["x4"]),
    ])
    return [
        ("Logistic regression", make_pipeline(preprocess, LogisticRegression(penalty=None)), {}),
        ("KNN", make_pipeline(preprocess, KNeighborsClassifier()), {
            "kneighborsclassifier__n_neighbors": [11, 31, 61],
        }),
        ("XGBoost", make_pipeline(preprocess, XGBClassifier(
            learning_rate=0.05, n_jobs=2, tree_method="hist", random_state=SEED,
        )), {
            "xgbclassifier__max_depth": [2, 4],
            "xgbclassifier__n_estimators": [100, 300],
        }),
    ]


def tune(estimator, grid, features, labels, folds):
    """Choose settings and cutoff using only the current outer training rows"""
    best_score = -1
    for params in ParameterGrid(grid):
        candidate = clone(estimator).set_params(**params)
        scores = cross_val_predict(candidate, features, labels, cv=folds, method="predict_proba")[:, 1]
        precision, recall, thresholds = precision_recall_curve(labels, scores)
        p, r = precision[:-1], recall[:-1]
        f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=p + r > 0)
        index = np.argmax(f1)
        if f1[index] > best_score:
            best_score = f1[index]
            best_params = params
            best_threshold = thresholds[index]
    return best_params, best_threshold


def main():
    data = pd.read_csv(ROOT / "data" / "train.csv")
    development, _holdout = train_test_split(
        data, test_size=0.2, stratify=data["Y"], random_state=SEED,
    )
    x = development.drop(columns=["ID", "Y"])
    y = development["Y"]
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    records = []
    for fold, (train, valid) in enumerate(outer.split(x, y), start=1):
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + fold)
        for name, estimator, grid in candidates():
            params, cutoff = tune(estimator, grid, x.iloc[train], y.iloc[train], inner)
            fitted = clone(estimator).set_params(**params).fit(x.iloc[train], y.iloc[train])
            probability = fitted.predict_proba(x.iloc[valid])[:, 1]
            predicted = probability >= cutoff
            actual = y.iloc[valid]
            records.append({
                "fold": fold, "model": name, "threshold": cutoff,
                "settings": ", ".join(f"{k.split('__')[-1]}={v}" for k, v in params.items()) or "main effects",
                "f1": f1_score(actual, predicted), "precision": precision_score(actual, predicted),
                "recall": recall_score(actual, predicted), "f1_at_0.5": f1_score(actual, probability >= 0.5),
            })
        print(f"Completed validation fold {fold}/5", flush=True)

    results = pd.DataFrame(records)
    metrics = ["f1", "precision", "recall", "f1_at_0.5"]
    print(results.groupby("model")[metrics].mean().round(4).to_string())
    output = ROOT / "results/01_model_comparison/model_comparison.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output.with_suffix(".csv.tmp"), index=False)
    output.with_suffix(".csv.tmp").replace(output)


if __name__ == "__main__":
    main()
