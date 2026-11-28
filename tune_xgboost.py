"""Local XGBoost tuning and baseline recovery"""

from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from analyze import ROOT, SEED, candidates


ROUNDS = (300, 600, 900)
OUTPUT = ROOT / "results/02_xgboost_tuning"


def save_atomic(path, write):
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_table(frame, name):
    save_atomic(OUTPUT / name, lambda path: frame.to_csv(path, index=False))


def profiles():
    for depth in (4, 6, 8, 10):
        yield dict(family="depthwise", grow_policy="depthwise", max_depth=depth, max_leaves=0,
                   min_child_weight=1, reg_lambda=1, subsample=1.0)
    for depth in (6, 8, 10):
        yield dict(family="regularized depthwise", grow_policy="depthwise", max_depth=depth,
                   max_leaves=0, min_child_weight=5, reg_lambda=5, subsample=0.8)
    for leaves in (32, 64):
        yield dict(family="leaf-wise", grow_policy="lossguide", max_depth=0, max_leaves=leaves,
                   min_child_weight=1, reg_lambda=1, subsample=1.0)


def metrics(y, probabilities, cutoff):
    labels = probabilities >= cutoff
    return dict(f1=f1_score(y, labels), precision=precision_score(y, labels, zero_division=0),
                recall=recall_score(y, labels), **{"f1_at_0.5": f1_score(y, probabilities >= 0.5)})


def verify_baselines(x, y, splits):
    old = pd.read_csv(ROOT / "results/01_model_comparison/model_comparison.csv", float_precision="round_trip").set_index(["fold", "model"])
    for fold, (train, valid) in enumerate(splits, 1):
        for name, estimator, _ in candidates():
            record = old.loc[(fold, name)]
            settings = {}
            if record.settings != "main effects":
                for setting in record.settings.split(", "):
                    key, value = setting.split("=")
                    settings[f"{estimator.steps[-1][0]}__{key}"] = int(value)
            fitted = clone(estimator).set_params(**settings).fit(x.iloc[train], y.iloc[train])
            probability = fitted.predict_proba(x.iloc[valid])[:, 1]
            actual = metrics(y.iloc[valid], probability, record.threshold)
            np.testing.assert_allclose(list(actual.values()), record[list(actual)].astype(float),
                                       rtol=0, atol=1e-12)


def fit_prefixes(estimator, params, x_train, y_train, x_valid):
    # Boosting adds one tree at a time. Score each prefix of the same fitted sequence
    model = clone(estimator).set_params(**params, n_estimators=max(ROUNDS)).fit(x_train, y_train)
    return np.column_stack([model.predict_proba(x_valid, iteration_range=(0, trees))[:, 1]
                            for trees in ROUNDS])


def cutoff_by_f1(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=p + r > 0)
    best = np.argmax(f1)
    return thresholds[best], f1[best]


def transformed_split(preprocess, x, y, train, valid):
    fitted = clone(preprocess).fit(x.iloc[train])
    return fitted.transform(x.iloc[train]), y.iloc[train], fitted.transform(x.iloc[valid])


def compare_fold(x, y, train, valid, fold):
    pipeline = candidates()[-1][1]
    preprocess, estimator = pipeline[0], pipeline[1]
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + fold)
    inner_data = [(b, transformed_split(preprocess, x, y, train[a], train[b]))
                  for a, b in inner.split(x.iloc[train], y.iloc[train])]
    outer_data = transformed_split(preprocess, x, y, train, valid)
    records = []
    for profile in profiles():
        params = {key: value for key, value in profile.items() if key != "family"}
        oof = np.empty((len(train), len(ROUNDS)))
        for validation_indices, data in inner_data:
            oof[validation_indices] = fit_prefixes(estimator, params, *data)
        probabilities = fit_prefixes(estimator, params, *outer_data)
        for column, trees in enumerate(ROUNDS):
            cutoff, inner_f1 = cutoff_by_f1(y.iloc[train], oof[:, column])
            records.append(dict(fold=fold, **profile, n_estimators=trees, learning_rate=0.05,
                                cutoff=cutoff, inner_f1=inner_f1,
                                **metrics(y.iloc[valid], probabilities[:, column], cutoff)))
    return records


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(ROOT / "data" / "train.csv")
    development, _ = train_test_split(data, test_size=0.2, stratify=data.Y, random_state=SEED)
    x, y = development.drop(columns=["ID", "Y"]), development.Y
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(outer.split(x, y))
    verify_baselines(x, y, splits)

    records = []
    for fold, (train, valid) in enumerate(splits, 1):
        records.extend(compare_fold(x, y, train, valid, fold))
        print(f"Validated all settings on fold {fold}/5.", flush=True)
    scores = pd.DataFrame(records)
    keys = list(next(profiles())) + ["n_estimators", "learning_rate"]
    matrix = scores.groupby(keys, sort=False).agg(
        folds=("fold", "count"), mean_f1=("f1", "mean"), sd_f1=("f1", "std"),
        mean_precision=("precision", "mean"), mean_recall=("recall", "mean"),
        mean_f1_at_0_5=("f1_at_0.5", "mean"),
    ).reset_index().sort_values("mean_f1", ascending=False)
    # Selection only sees inner scores. Outer scores evaluate that selection rule
    selected = scores.loc[scores.groupby("fold").inner_f1.idxmax()]
    save_table(scores, "fold_scores.csv")
    save_table(matrix, "tuning_matrix.csv")
    save_table(selected, "nested_selection.csv")
    print(matrix.head(5).to_string(index=False), flush=True)
    print("Nested selection mean F1:", selected.f1.mean(), flush=True)


if __name__ == "__main__":
    main()
