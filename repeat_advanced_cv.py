"""Check sensitivity to fold assignment after the main search"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from advanced_xgb import DevelopmentModel, FEATURES, KEYS, OUTPUT, get_data, save_table
from tune_xgboost import cutoff_by_f1, metrics


def main():
    candidates = pd.read_csv(OUTPUT / "development_models.csv", keep_default_na=False)
    x, y = get_data()
    frame = pd.DataFrame(x, columns=FEATURES)
    records = []
    for seed in (73, 119):
        outer = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (train, valid) in enumerate(outer.split(x, y), 1):
            inner = StratifiedKFold(3, shuffle=True, random_state=seed + fold)
            inner_splits = list(inner.split(x[train], y[train]))
            for setting in candidates[KEYS].itertuples(index=False, name=None):
                calibration = np.empty(len(train))
                for fit, calibrate in inner_splits:
                    # 0.5 is unused when requesting probabilities.
                    candidate = DevelopmentModel().fit(x[train[fit]], y[train[fit]], setting, 0.5)
                    calibration[calibrate] = candidate.predict_proba(frame.iloc[train[calibrate]])[:, 1]
                cutoff, _ = cutoff_by_f1(y[train], calibration)
                candidate = DevelopmentModel().fit(x[train], y[train], setting, cutoff)
                scores = candidate.predict_proba(frame.iloc[valid])[:, 1]
                records.append(dict(seed=seed, fold=fold, **dict(zip(KEYS, setting)), cutoff=cutoff,
                                    **metrics(y[valid], scores, cutoff)))
        print(f"Completed five folds for seed {seed}", flush=True)
    result = pd.DataFrame(records)
    save_table(result, "repeat_scores.csv")
    print(result.groupby(["family", "seed"]).f1.mean().to_string())


if __name__ == "__main__":
    main()
