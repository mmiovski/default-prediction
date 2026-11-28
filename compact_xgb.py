"""Cross-fitted group-rate and direction features for standalone XGBoost"""
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold

from advanced_xgb import FEATURES, RegionFeatures, SEED, get_data, group_index, save_table
from tune_xgboost import cutoff_by_f1, metrics
from xgboost import XGBClassifier


RECIPES = ("directions", "group rates", "risk index")
PROFILES = {1: (0.10, 12), 2: (0.07, 15), 3: (0.04, 20)}
ROUNDS = (60, 150, 320)


class GroupSummary:
    def fit(self, x, y):
        self.regions = RegionFeatures().fit(x, y)
        group = group_index(x, self.regions.cuts)
        counts = np.bincount(group, minlength=32)
        defaults = np.bincount(group, weights=y, minlength=32)
        self.log_odds = logit((defaults + 10*y.mean()) / (counts + 10))
        return self

    def transform(self, x):
        pos, high_b, high_c, h, special = self.regions.cuts.groups(x)
        aligned_u, aligned_v, total, _ = self.regions.aligned(x).T
        # The prevalence offset adjusts the projection for differing group default rates
        prior = self.log_odds[group_index(x, self.regions.cuts)]
        index = total + prior
        gate_features = np.column_stack((total, aligned_u, aligned_v, pos, high_b, high_c,
                                         h, special, x[:,2]))
        return {
            "directions": gate_features,
            "group rates": np.column_stack((gate_features, prior, index)),
            "risk index": np.column_stack((index, total, prior, 1.25*aligned_u+aligned_v, x[:,2])),
        }


def training_features(x, y):
    folds = StratifiedKFold(5, shuffle=True, random_state=908)
    summaries = {}
    for train, valid in folds.split(x, y):
        transformed = GroupSummary().fit(x[train], y[train]).transform(x[valid])
        for name, columns in transformed.items():
            if name not in summaries:
                summaries[name] = np.empty((len(x), columns.shape[1]))
            summaries[name][valid] = columns
    return summaries


def tree(depth, rounds):
    rate, min_weight = PROFILES[depth]
    return XGBClassifier(max_depth=depth, n_estimators=rounds, learning_rate=rate,
                         min_child_weight=min_weight, reg_lambda=8,
                         random_state=SEED, n_jobs=2, tree_method="hist")


def split_scores(x, y, train, valid):
    training = training_features(x[train], y[train])
    scoring = GroupSummary().fit(x[train], y[train]).transform(x[valid])
    predictions = []
    for recipe in RECIPES:
        for depth in PROFILES:
            model = tree(depth, max(ROUNDS)).fit(training[recipe], y[train])
            for rounds in ROUNDS:
                predictions.append(model.predict_proba(scoring[recipe], iteration_range=(0, rounds))[:,1])
    return np.column_stack(predictions)


class CompactModel:
    def fit(self, x, y, setting, cutoff):
        self.recipe, depth, rounds = setting
        self.cutoff = float(cutoff)
        self.summary = GroupSummary().fit(x, y)
        self.tree = tree(depth, rounds).fit(training_features(x, y)[self.recipe], y)
        return self

    def predict_proba(self, frame):
        x = frame[FEATURES].to_numpy()
        return self.tree.predict_proba(self.summary.transform(x)[self.recipe])

    def predict(self, frame):
        return (self.predict_proba(frame)[:,1] >= self.cutoff).astype(int)


def repeat(x, y, setting):
    frame = pd.DataFrame(x, columns=FEATURES)
    rows = []
    for seed in (73, 119):
        outer = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (train, valid) in enumerate(outer.split(x, y), 1):
            inner = StratifiedKFold(3, shuffle=True, random_state=seed+fold)
            calibration = np.empty(len(train))
            for a, b in inner.split(x[train], y[train]):
                fit = CompactModel().fit(x[train[a]], y[train[a]], setting, 0.5)
                calibration[b] = fit.predict_proba(frame.iloc[train[b]])[:,1]
            cutoff, _ = cutoff_by_f1(y[train], calibration)
            fit = CompactModel().fit(x[train], y[train], setting, cutoff)
            prob = fit.predict_proba(frame.iloc[valid])[:,1]
            rows.append(dict(seed=seed, fold=fold, cutoff=cutoff, **metrics(y[valid], prob, cutoff)))
    save_table(pd.DataFrame(rows), "compact_repeats.csv")


def main():
    x, y = get_data()
    settings = [(r,d,n) for r in RECIPES for d in PROFILES for n in ROUNDS]
    outer = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = np.empty((len(x), len(settings)))
    rows = []
    for fold, (train, valid) in enumerate(outer.split(x, y), 1):
        inner = StratifiedKFold(3, shuffle=True, random_state=SEED+fold)
        calibration = np.empty((len(train), len(settings)))
        for a,b in inner.split(x[train], y[train]):
            calibration[b] = split_scores(x, y, train[a], train[b])
        oof[valid] = split_scores(x, y, train, valid)
        for j,(recipe,depth,rounds) in enumerate(settings):
            cutoff, inner_f1 = cutoff_by_f1(y[train], calibration[:,j])
            rows.append(dict(recipe=recipe, depth=depth, trees=rounds, fold=fold, cutoff=cutoff,
                             inner_f1=inner_f1, **metrics(y[valid], oof[valid,j], cutoff)))
        print(f"Compact search fold {fold}/5 complete.", flush=True)
    scores = pd.DataFrame(rows)
    save_table(scores, "compact_folds.csv")
    selected = scores.loc[scores.groupby("fold").inner_f1.idxmax()]
    save_table(selected, "compact_nested.csv")
    summary = scores.groupby(["recipe","depth","trees"])[["f1","precision","recall"]].mean()
    save_table(summary.sort_values("f1",ascending=False).reset_index(), "compact_matrix.csv")
    cutoff_score = [cutoff_by_f1(y, oof[:,j]) for j in range(len(settings))]
    winner = max(range(len(settings)), key=lambda j:cutoff_score[j][1])
    cutoff = cutoff_score[winner][0]
    save_table(pd.DataFrame([dict(zip(["recipe","depth","trees"], settings[winner]))]).assign(cutoff=cutoff),
               "compact_model.csv")
    print("Nested mean F1:", selected.f1.mean(), "development candidate:", settings[winner], flush=True)
    repeat(x, y, settings[winner])


if __name__=="__main__":
    main()
