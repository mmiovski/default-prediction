"""Development-only exploration and XGBoost refits"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline

from analyze import ROOT, SEED, CONTINUOUS, candidates
from tune_xgboost import cutoff_by_f1, metrics, save_atomic


OUTPUT = ROOT / "results/03_default_exploration"
RECIPES = ("Original", "Cap x3", "x1 sign", "x1 sign and x6-x7", "Group interaction", "Group interaction and abs(x6)")


def save_table(frame, name):
    save_atomic(OUTPUT / name, lambda path: frame.to_csv(path, index=False))


def grouped_rates(frame, groups):
    return frame.groupby(groups, observed=True).Y.agg(rows="size", defaults="sum", rate="mean").reset_index()


def explore(d):
    x = d.drop(columns=["ID", "Y"])
    quality = dict(rows=len(d), defaults=int(d.Y.sum()), missing_cells=int(d.isna().sum().sum()),
                   infinite_cells=int(np.isinf(d).sum().sum()), duplicate_ids=int(d.ID.duplicated().sum()),
                   duplicate_feature_rows=int(x.duplicated().sum()), unexpected_labels=int((~d.Y.isin([0, 1])).sum()))
    profiles, flagged, rates = [], [], []
    for col in x:
        s = x[col]
        q1, q3 = s.quantile([0.25, 0.75])
        profile = dict(feature=col, levels=s.nunique(), minimum=s.min(), q1=q1, median=s.median(),
                       q3=q3, maximum=s.max(), missing=s.isna().sum())
        if col in CONTINUOUS:
            low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            mask = (s < low) | (s > high)
            profile.update(skew=s.skew(), lower_fence=low, upper_fence=high, below=(s < low).sum(),
                           above=(s > high).sum(), flagged_rate=d.loc[mask, "Y"].mean(),
                           unflagged_rate=d.loc[~mask, "Y"].mean())
            flagged.append(d.loc[mask, ["ID", "Y"]].assign(feature=col, value=s[mask],
                           tail=np.where(s[mask] < low, "low", "high")))
            groups = pd.qcut(s, 10)
        else:
            groups = s
        profiles.append(profile)
        rate = grouped_rates(d, groups.rename("bin")).assign(feature=col)
        rate["bin"] = rate.bin.astype(str)
        rates.append(rate)
    outliers = pd.concat(flagged, ignore_index=True)
    quality["rows_with_any_iqr_flag"] = outliers.ID.nunique()
    save_table(pd.DataFrame([quality]), "quality.csv")
    save_table(pd.DataFrame(profiles), "predictors.csv")
    save_table(outliers, "outlier_flags.csv")
    save_table(pd.concat(rates, ignore_index=True), "default_rates.csv")
    corr = x[CONTINUOUS].corr()
    save_table(corr.rename_axis("feature").reset_index(), "continuous_correlations.csv")

    gap = d.x6 - d.x7
    gap_bin = (pd.qcut(gap, 6, labels=False) + 1).rename("sixth")
    interaction = grouped_rates(d, [d.x5, gap_bin])
    save_table(interaction, "interaction_rates.csv")
    sign = grouped_rates(d, (d.x1 > 0).rename("x1_positive"))
    save_table(sign, "x1_sign.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")
    title = ["The long right tail of x3", "Default rate by sign of x1", "Default rate by x6 − x7"]
    for ax, heading in zip(axes, title):
        ax.set_title(heading, loc="left", fontsize=13, pad=12)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].hist(d.x3, bins=45, color="#406a81")
    q1, q3 = d.x3.quantile([0.25, 0.75])
    axes[0].axvline(q3 + 1.5 * (q3-q1), color="#a54724", ls="--", label="Upper IQR fence")
    axes[0].legend(frameon=False)
    axes[0].set(xlabel="x3", ylabel="Records")
    axes[1].bar(["x1 ≤ 0", "x1 > 0"], sign.rate, color=["#7698a7", "#245777"], width=0.58)
    for i, rate in enumerate(sign.rate):
        axes[1].text(i, rate + 0.015, f"{rate:.1%}", ha="center")
    for value, group in interaction.groupby("x5"):
        axes[2].plot(group.sixth, group.rate, marker="o", label=f"x5 = {value}")
    axes[2].legend(frameon=False)
    axes[2].set(xlabel="Sixths of x6 − x7 (low to high)", xticks=range(1, 7))
    for ax in axes[1:]:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set(ylim=(0, 0.65), ylabel="Default rate")
    save_atomic(OUTPUT / "data_patterns.png", lambda path: fig.savefig(path, format="png", dpi=155))
    plt.close(fig)
    print(quality, flush=True)


class DataPatterns(TransformerMixin, BaseEstimator):
    """Fit the optional tail cap on training rows. All other features are row-wise."""
    def __init__(self, recipe):
        self.recipe = recipe

    def fit(self, x, y=None):
        if self.recipe == "Cap x3":
            q1, q3 = x.x3.quantile([0.25, 0.75])
            self.upper_ = q3 + 1.5 * (q3 - q1)
        return self

    def transform(self, x):
        out = x.copy()
        if self.recipe == "Cap x3":
            out["x3"] = x.x3.clip(upper=self.upper_)
        if self.recipe in RECIPES[2:]:
            out["x1_positive"] = (x.x1 > 0).astype(int)
        if self.recipe in RECIPES[3:]:
            out["x6_minus_x7"] = x.x6 - x.x7
        if self.recipe in RECIPES[4:]:
            out["group_direction"] = np.where(x.x5 == 2, out.x6_minus_x7, -out.x6_minus_x7)
        if self.recipe == "Group interaction and abs(x6)":
            out["abs_x6"] = x.x6.abs()
        return out


def make_model(recipe):
    prior = candidates()[-1][1]
    preprocessor = clone(prior[0]).set_params(remainder="passthrough")
    tree = clone(prior[1]).set_params(max_depth=6, n_estimators=300)
    return make_pipeline(DataPatterns(recipe), preprocessor, tree)


def compare(d):
    x, y = d.drop(columns=["ID", "Y"]), d.Y
    splits = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, y))
    rows = []
    for recipe in RECIPES:
        model = make_model(recipe)
        for fold, (train, valid) in enumerate(splits, 1):
            inner = StratifiedKFold(3, shuffle=True, random_state=SEED + fold)
            scores = cross_val_predict(model, x.iloc[train], y.iloc[train], cv=inner,
                                       method="predict_proba")[:, 1]
            cutoff, _ = cutoff_by_f1(y.iloc[train], scores)
            fitted = clone(model).fit(x.iloc[train], y.iloc[train])
            predictions = fitted.predict_proba(x.iloc[valid])[:, 1]
            rows.append(dict(recipe=recipe, fold=fold, cutoff=cutoff,
                             **metrics(y.iloc[valid], predictions, cutoff)))
        print(f"{recipe}: complete", flush=True)

    results = pd.DataFrame(rows)
    historical = pd.read_csv(ROOT / "results/02_xgboost_tuning" / "fold_scores.csv")
    control = historical.query("family == 'depthwise' and max_depth == 6 and n_estimators == 300")
    raw = results[results.recipe == "Original"].set_index("fold").f1
    np.testing.assert_allclose(raw.sort_index(), control.set_index("fold").f1.sort_index(), atol=1e-12, rtol=0)
    results["f1_change"] = results.f1 - results.fold.map(raw)
    save_table(results, "fold_scores.csv")
    summary = results.groupby("recipe", sort=False).agg(f1=("f1", "mean"),
                  precision=("precision", "mean"), recall=("recall", "mean"),
                  f1_change=("f1_change", "mean"), folds_improved=("f1_change", lambda s: (s > 0).sum()))
    save_table(summary.reset_index(), "refit_comparison.csv")
    print(summary.to_string(), flush=True)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(ROOT / "data" / "train.csv")
    development, _ = train_test_split(data, test_size=0.2, stratify=data.Y, random_state=SEED)
    explore(development)
    compare(development)


if __name__ == "__main__":
    main()
