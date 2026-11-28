"""Refit the selected XGBoost model and prepare the local Kaggle CSV"""
import joblib
import numpy as np
import pandas as pd

from advanced_xgb import FEATURES, OUTPUT
from analyze import ROOT
from compact_xgb import CompactModel
from tune_xgboost import save_atomic


def main():
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    if list(sample.columns) != ["ID", "Y"] or sample.ID.hasnans or test.ID.hasnans:
        raise ValueError("Invalid submission template or missing test IDs.")
    if not sample.ID.is_unique or not test.ID.is_unique or set(sample.ID) != set(test.ID):
        raise ValueError("The sample and test IDs must match one-to-one.")
    settings = pd.read_csv(OUTPUT / "compact_model.csv", float_precision="round_trip").iloc[0]
    model = CompactModel().fit(
        train[FEATURES].to_numpy(), train.Y.to_numpy(),
        (settings.recipe, int(settings.depth), int(settings.trees)), settings.cutoff,
    )
    ordered = test.set_index("ID").loc[sample.ID]
    probabilities = model.predict_proba(ordered)[:, 1]
    if not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Invalid predicted probabilities.")
    result = sample.assign(Y=(probabilities >= model.cutoff).astype(int))
    model_path = OUTPUT / "compact_xgboost_all_train.joblib"
    save_atomic(model_path, lambda path: joblib.dump(model, path, compress=3))
    np.testing.assert_array_equal(joblib.load(model_path).predict(ordered), result.Y)
    output = ROOT / "solution.csv"
    save_atomic(output, lambda path: result.to_csv(path, index=False))
    pd.testing.assert_frame_equal(pd.read_csv(output), result)
    print(f"Trained on {len(train)} rows. Verified {len(result)} predictions: {result.Y.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
