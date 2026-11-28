# Default Prediction Methodology

## 1. Data

| File | Role |
|---|---|
| `train.csv` | 15,000 labeled cases, 10 predictors (`x1` through `x10`), and an ID. 4,173 defaulted (`Y = 1`), a 27.82% default rate |
| `test.csv` | 10,000 cases with the same predictors and no outcome. These receive predictions |
| `sample_submission.csv` | Gives the required ID order and `ID,Y` format. Its zeros are placeholders |

An initial check summarized the training columns and counted missing values before the first model fits.

## 2. Initial Model Comparison

`analyze.py` compares logistic regression, KNN, and XGBoost.

- `candidates()` defines each model, its preprocessing, and the settings to try. All three models use the same preprocessing.
  - Numeric: `x1`, `x2`, `x3`, `x6`, `x7`, `x8`, and `x9` are standardized as (value − training mean) / training standard deviation, giving standardized scores. Each fit learns those statistics from its training rows, putting predictors on a common scale for KNN distances.
  - Categorical: `x5` and `x10` are treated as unordered categories, with one 0/1 indicator per category.
  - Binary: `x4` passes through as supplied.
- `main()` sets aside 3,000 cases and splits the other 12,000 into five outer folds with similar default rates. In each round, it uses 9,600 cases for tuning and refitting, then scores the model on the remaining 2,400 and saves one result per model.
- `tune()` uses stratified cross validation with 3 folds inside each outer fold, splitting the 9,600 training cases into three groups of 3,200 with similar default rates. For each candidate setting, it trains on two groups and predicts the third, rotating until every case has one prediction. It pools those predictions and selects the setting and classification threshold with the highest F1.

| Model | Settings Tried and Selected | Mean F1, Tuned Cutoff | Mean F1, 0.5 Cutoff |
|---|---|---:|---:|
| Logistic regression | Only the cutoff was tuned, with no coefficient penalty | 0.514 | 0.154 |
| K nearest neighbors | Tried 11, 31, or 61 neighbors, selecting 31 in three folds and 61 in two | 0.582 | 0.362 |
| XGBoost | Tested depths 2 and 4 with 100 or 300 trees, at learning rate 0.05, with depth 4 and 300 trees selected in all five folds | 0.651 | 0.578 |

Logistic regression: This is the baseline model. Its prediction cutoff is its classification threshold. The five fitted thresholds ranged from 24.7% to 26.2%, so a case with 30% predicted default risk would be classified as a default in every fold.

KNN: Estimated default risk is the fraction of the nearest `k` cases that defaulted. The grid compares a local estimate (11 neighbors) with progressively smoother estimates (31 and 61). All three are odd, which rules out a tied vote at the fixed 0.5 threshold. The original plan called for a small range of neighbor counts to keep the baseline interpretable. It gives no formula for the exact counts.

XGBoost: Depth limits successive splits within each tree. Tree count controls how many rounds refine the predictions. The initial plan called for shallow trees and a small grid. The exact grid values have no recorded formula. Depth 4 and 300 trees were the largest values tested and won all five folds, motivating the wider search in Section 3.

Scoring: F1 balances precision (how often a default prediction is correct) and recall (how many defaults are caught). `f1` uses the tuned threshold. `f1_at_0.5` uses a fixed 50% threshold on the same probabilities, showing how much tuning the threshold helped. XGBoost ranked first in every outer fold using the tuned threshold.

Reading `results/01_model_comparison/model_comparison.csv`: Its 15 rows cover three models across five outer folds. In fold 1, XGBoost used a 34.24% threshold and scored 0.631 F1, compared with 0.557 at the 50% threshold.

## 3. Expanded XGBoost Tuning

### Baseline Verification

Before expanding the XGBoost search, the script refitted logistic regression, KNN, and baseline XGBoost on each of the five original folds and checked their validation scores against `results/01_model_comparison/model_comparison.csv`. The original run archived the 15 fitted models in `results/02_xgboost_tuning/baseline_fits.joblib` with their classification thresholds and validation row IDs, plus the random seed and software versions.

### Wider Tuning Search

`tune_xgboost.py` then tested nine tree configurations at 300, 600, and 900 trees (27 combinations) with the learning rate fixed at 0.05. It varied tree depth, regularization, and how trees chose their next split.

Within each of the same five outer folds, stratified cross validation with 3 folds selected the settings and classification threshold by F1. All five selected 300 trees, though their tree configurations differed. Mean F1 across outer folds rose from 0.651 for the original XGBoost comparison to 0.678 after tuning.

### Tree Configurations

Each row specifies one tree configuration. The last three columns show mean F1 across the five outer folds for each tree count, using the threshold chosen within each fold.

| Growth Style | Max Depth | Max Leaves | Min Child Weight | L2 Penalty | Rows per Tree | F1 at 300 Trees | F1 at 600 Trees | F1 at 900 Trees |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Depthwise | 4 | Uncapped | 1 | 1 | 100% | 0.651 | 0.651 | 0.649 |
| Depthwise | 6 | Uncapped | 1 | 1 | 100% | 0.677 | 0.667 | 0.656 |
| Depthwise | 8 | Uncapped | 1 | 1 | 100% | 0.669 | 0.658 | 0.649 |
| Depthwise | 10 | Uncapped | 1 | 1 | 100% | 0.661 | 0.658 | 0.656 |
| Regularized depthwise | 6 | Uncapped | 5 | 5 | 80% | 0.673 | 0.665 | 0.657 |
| Regularized depthwise | 8 | Uncapped | 5 | 5 | 80% | 0.669 | 0.660 | 0.649 |
| Regularized depthwise | 10 | Uncapped | 5 | 5 | 80% | 0.666 | 0.657 | 0.654 |
| Leafwise | Uncapped | 32 | 1 | 1 | 100% | 0.677 | 0.667 | 0.659 |
| Leafwise | Uncapped | 64 | 1 | 1 | 100% | 0.674 | 0.663 | 0.658 |

Depthwise growth splits nodes closest to the root first. Leafwise growth splits the leaf with the largest expected reduction in loss. The regularized depthwise configurations require more training weight in each child, penalize large leaf scores more strongly, and sample 80% of training rows per tree.

All nine configurations had their highest mean F1 at 300 trees. The strongest single configuration averaged 0.677 F1 (depthwise, depth 6, 300 trees). The 0.678 reported above evaluates the full tuning procedure, which could choose a different configuration in each fold.

### Functions in `tune_xgboost.py`

| Function | Role |
|---|---|
| `main()` | Recreates the original data split, verifies the baselines, and runs five outer folds, saving all 135 fold results, a summary of the 27 combinations, and the settings selected by inner F1 in each fold |
| `verify_baselines()` | Refits all 15 original combinations of models and folds using the saved settings and checks their scores against `results/01_model_comparison/model_comparison.csv` using each fold’s original threshold |
| `profiles()` | Defines the nine sets of tree growth and regularization settings listed above |
| `compare_fold()` | Tests all 27 combinations in one outer fold, choosing each threshold from predictions across 3 inner folds and scoring it on the outer validation cases |
| `transformed_split()` | Learns the scaling and category encoding from the training rows of each split, then applies those transformations to both training and validation rows |
| `fit_prefixes()` | Fits 900 trees once per configuration and training split, then predicts using the first 300, 600, and 900 trees of that same model |
| `cutoff_by_f1()` | Compares classification thresholds on the pooled inner validation predictions and returns the threshold with the highest F1 and its score |
| `metrics()` | Calculates F1, precision, and recall at the tuned threshold, plus F1 at the fixed 0.5 threshold |
| `save_table()` | Writes each results table as a CSV in `results/02_xgboost_tuning/` using `save_atomic()` |
| `save_atomic()` | Writes to a temporary file first and replaces the destination only after the write succeeds, so an interrupted save cannot leave a partial results file at the destination |

### `results/02_xgboost_tuning/fold_scores.csv`

Each of the 135 rows records one of 27 settings on one of five outer folds. For depthwise growth at depth 6 with 300 trees, fold 1 gave an inner F1 of 0.680 at a 33.42% cutoff and an outer F1 of 0.661 at that same cutoff. Later, `explore_defaults.py` reproduced the five outer F1 scores for this configuration as a baseline for testing changes to the predictors.

### `results/02_xgboost_tuning/tuning_matrix.csv`

The 135 outer fold results are summarized in 27 rows, one per setting, ranked by mean F1 across five folds. The two highest means were 0.67725 for depth 6 and 0.67704 for 32 leaves, both with 300 trees. The depthwise model had higher mean precision (63.9% versus 62.1%), while the leafwise model had higher mean recall (74.6% versus 72.4%).

### `results/02_xgboost_tuning/nested_selection.csv`

Each row shows the configuration with the highest F1 across 3 inner folds for one outer fold. All five selected configurations used 300 trees.

| Outer Fold | Selected Configuration | Outer F1 |
|---|---|---:|
| 1 | Leafwise, 32 leaves | 0.654 |
| 2 | Leafwise, 32 leaves | 0.669 |
| 3 | Depthwise, depth 10 | 0.688 |
| 4 | Leafwise, 32 leaves | 0.686 |
| 5 | Regularized depthwise, depth 6 | 0.691 |

Mean outer F1 was **0.678** on cases excluded from model selection.

## 4. Exploring Default Patterns and Testing New Predictors

### Preliminary Interaction Screen

#### How the Gap Was Discovered

Before writing `explore_defaults.py`, the analysis screened all 45 pairs of the ten predictors on the development data. It grouped continuous predictors into quarters and ranked pairs by how far observed default rates departed from what the two individual predictors suggested. The pair of `x5` and `x7` ranked second and the pair of `x5` and `x6` ranked third. Within `x5 = 2`, defaults rose from about 20% to 47% across the lowest to highest quarter of `x6`, and fell from 46% to 23% across the quarters of `x7`.

A second analysis compared the sum, difference, and product of `x6` and `x7`, each divided into six groups. The difference showed the clearest reversal across `x5` categories, which motivated testing the gap and the form with its sign adjusted by group. The original pair screen and comparison of the three forms were separate exploratory steps. The saved script reproduces the gap comparison in `explore()`.

### Data Quality (`results/03_default_exploration/quality.csv`)

`explore_defaults.py` then recorded the data checks and predictor summaries before fitting the six predictor sets.

Of the 12,000 development cases, 3,338 defaulted (27.82%). There were no missing or infinite values, duplicate IDs, duplicate predictor rows, or invalid outcome labels. The boxplot rule flagged 821 cases (6.84%) with at least one numeric predictor more than 1.5 interquartile ranges below the first quartile or above the third. All 821 cases were retained in the analysis.

### Predictor Summaries (`results/03_default_exploration/predictors.csv`)

Each of the ten rows summarizes one predictor’s range, quartiles, and missing values. For continuous predictors, the table also records outlier counts and default rates inside and outside the outlier fences. For `x6`, 45 of the 90 flagged cases defaulted (50.0%), compared with 27.6% among the other cases.

### Individual Outlier Flags (`results/03_default_exploration/outlier_flags.csv`)

Each row records the case ID, observed outcome, predictor, flagged value, and whether it fell below or above that predictor’s outlier fence. There were 871 flags across 821 cases: 773 cases had one flag, 46 had two, and two had three. The analysis retained all flagged cases.

### Observed Default Rates (`results/03_default_exploration/default_rates.csv`)

This descriptive step examined one predictor at a time in the 12,000 development cases. Continuous predictors were divided into ten groups of roughly equal size, and binary or categorical predictors were grouped by value. Each row gives the number of defaults divided by the number of cases in that group. For `x5 = 2`, 975 of 3,057 cases defaulted (31.9%), compared with 26.5% for `x5 = 0` and 26.3% for `x5 = 1`. Later, `compare()` tested whether features suggested by this exploration improved validation F1.

### Correlations Among Continuous Predictors (`results/03_default_exploration/continuous_correlations.csv`)

Pearson correlations measured how closely pairs of the seven continuous predictors moved together across the 12,000 development cases. Only `x1` and `x9` showed a substantial linear relationship (r = 0.748). All other pairs had absolute correlations below 0.025. Both `x1` and `x9` were retained in the original XGBoost predictor set.

### Default Rates by Gap and Group (`results/03_default_exploration/interaction_rates.csv`)

The 12,000 development cases were ranked by `x6 − x7` and divided into six groups of 2,000. Each group was then split by `x5`, giving 18 rows with case counts, defaults, and observed default rates.

| `x5` | Lowest Sixth of the Gap | Highest Sixth of the Gap |
|---|---:|---:|
| 0 | 42.7% | 22.5% |
| 1 | 39.5% | 22.4% |
| 2 | 19.4% | 57.4% |

### Default Rates by Sign of `x1` (`results/03_default_exploration/x1_sign.csv`)

Among development cases with `x1 ≤ 0`, 834 of 5,889 defaulted (14.2%). With `x1 > 0`, 2,504 of 6,111 defaulted (41.0%), about 2.9 times the rate in the first group.

### Exploration Figure (`results/03_default_exploration/data_patterns.png`)

The `explore()` function in `explore_defaults.py` saved this figure from the 12,000 development cases before the six predictor sets were compared.

- Left panel: The `x3` histogram has a long right tail. The dashed line marks the upper outlier threshold (3.23), exceeded by 408 cases.
- Middle panel: The observed default rate was 14.2% for `x1 ≤ 0` and 41.0% for `x1 > 0`.
- Right panel: From the lowest to the highest sixth of `x6 − x7`, defaults rose from 19.4% to 57.4% for `x5 = 2` and fell to about 22% for the other groups. This reversal motivated testing the group interaction.

### Why These Predictors Were Tested

| Change Tested | Evidence in the 12,000 Development Cases | Where to Look in `results/03_default_exploration/` |
|---|---|---|
| Cap high `x3` | 408 values exceeded the upper fence and none fell below the lower fence, prompting a test of whether capping the right tail helped | `predictors.csv`, row for `x3` |
| Add `x1 > 0` | The observed difference at zero motivated adding an explicit sign indicator alongside the original numeric predictor. Mean validation F1 fell slightly, from 0.6772 to 0.6762 | `x1_sign.csv` |
| Add `x6 − x7` | The pair screen and subsequent comparison above identified the gap. Adding it lets a tree split directly on the difference | `interaction_rates.csv`, column `sixth` |
| Change the gap’s sign by `x5` | Default rates moved in opposite directions across the gap for different `x5` groups. Reversing the gap for groups 0 and 1 aligns the directions | `interaction_rates.csv` and the right panel of `data_patterns.png` |
| Add `abs(x6)` | Defaults were elevated in both outlier tails of `x6`: 24 of 44 low values and 21 of 46 high values defaulted, versus 27.6% among the other cases. This motivated testing distance from zero. Adding it lowered mean F1 | `predictors.csv`, row for `x6`, and `outlier_flags.csv`, filtered to `x6` |

In `explore_defaults.py`, `explore()` calculates the outlier flags and group rates, and `DataPatterns.fit()` and `DataPatterns.transform()` prepare the predictors for fitting.

### Validation Results

The script compared six predictor sets using the same XGBoost model with depth 6 and 300 trees. Three inner folds tuned each classification threshold, and five outer folds measured F1. The original predictor set reproduced the earlier 0.67725 mean F1.

#### Fold Scores (`results/03_default_exploration/fold_scores.csv`)

Each of the 30 rows scores one predictor set on one outer fold. The `f1_change` column compares it with the original predictors on the same validation cases. The group interaction’s largest gain came in fold 2, where F1 rose from 0.6592 to 0.6707 (+0.0115).

#### Comparison Across Folds (`results/03_default_exploration/refit_comparison.csv`)

Each row averages the five validation folds for one predictor set.

| Predictor Set | Mean Outer F1 |
|---|---:|
| Original predictors | 0.67725 |
| Cap extreme high values of `x3` | 0.67487 |
| Add an indicator for positive `x1` | 0.67622 |
| Add the `x1` indicator and the difference `x6 − x7` | 0.67813 |
| Also use the difference with its sign reversed when `x5 ≠ 2` | 0.67975 |
| Also add the absolute value of `x6` | 0.67606 |

The group interaction improved F1 in four of five folds, with a mean gain of 0.00251 over the original predictors. Compared with the original predictors, mean precision rose from 63.9% to 65.1% and mean recall fell from 72.4% to 71.3%. The patterns were discovered on the same 12,000 cases used for cross validation, so this gain was exploratory. The 3,000 cases reserved for validation were excluded from development. The saved results report cross validation scores only. Those cases later joined the final fit on all 15,000 labeled cases.

#### Saved Development Models (`results/03_default_exploration/refit_*.joblib`)

The original run refitted each XGBoost pipeline with depth 6 and 300 trees on all 12,000 development cases. Each archive stores the predictor set, fitted preprocessing and model, and the classification threshold chosen to maximize F1 on pooled predictions for cases held out in each fold.

| Archive | Predictor Set | Saved Threshold |
|---|---|---:|
| `refit_0.joblib` | Original ten predictors | 30.71% |
| `refit_1.joblib` | Original predictors with high `x3` values capped | 36.85% |
| `refit_2.joblib` | Original predictors plus the `x1 > 0` indicator | 30.61% |
| `refit_3.joblib` | Sign indicator and `x6 − x7` added to the original predictors | 32.85% |
| `refit_4.joblib` | Same as refit 3, plus the gap with its sign adjusted by `x5` | 33.59% |
| `refit_5.joblib` | Same as refit 4, plus the absolute value of `x6` | 33.50% |

The exploration CSVs documented which patterns warranted further testing. In particular, the relationship between the gap `x6 − x7` and default risk reversed across `x5` groups. The modest F1 gain for the group interaction motivated testing more detailed group definitions. The later `advanced_xgb.py` reads `data/train.csv` directly, learns split points on its training rows, and constructs versions of the gap for each group.

## 5. Advanced Models and the Final Fit

Four scripts share the `results/04_advanced_models/` output folder. The first three use the same 12,000 development cases. The final script refits the selected model on all 15,000 labeled cases.

### 5.1 Learning Patterns Within Groups (`advanced_xgb.py`)

The earlier exploration showed that the relationship between default and `x6 − x7` changed with `x5`. This stage tested whether finer groups could capture when high or low values of `x6` and `x7` indicated higher risk.

#### How the Finer Interactions Were Found

After the initial screen of 45 pairs, the advanced exploration used shallow decision trees and subgroup tables on the 12,000 development cases, then fitted small logistic regressions within groups to inspect the coefficients of `x6` and `x7`. Their relationships with default pointed in the same direction in some groups and opposite directions in others. This motivated the proposed group definitions and predictors with signs adjusted by group. During validation, the script relearned cutoffs and directions from each training fold. The separate repeat script changed fold assignments to check the stability of selected settings.

#### What the Hybrid Predicts

Logistic regression first supplies each case’s starting log odds of default. XGBoost uses those log odds as its starting score (`base_margin`) and learns tree adjustments. The sum is converted to a single probability and classified with a tuned threshold. The submitted model used the separate compact standalone XGBoost pipeline.

| Function or Class | Role in the Analysis |
|---|---|
| `get_data()` | Recreates the stratified development split of 12,000 rows and returns the ten predictors and outcomes |
| `split_point()` | Sorts a predictor and tests cutoffs between distinct values. It chooses the cutoff that best separates the supplied outcome signals, requiring at least 50 cases or roughly one twelfth of the subset on each side, whichever is larger |
| `ChangePoints.fit()` and `.groups()` | Learn the first split on `x1` from default outcomes. Within selected subgroups, learn cutoffs for `x2` and `x3` using default outcomes and their relationships with `x6` and `x7`. Apply those cutoffs to new rows |
| `group_index()` | Combines five yes/no indicators into up to 32 groups: whether `x1`, `x2`, and `x3` exceed their respective cutoffs, binary `x4`, and whether `x5 = 2` |
| `expanded()` | Builds tree inputs including the sum and difference of `x6` and `x7`, a difference whose sign depends on the group, and optional curved relationships such as squared terms and products |
| `logistic_basis()` | Builds logistic regression inputs with shared effects and adjustments for each group to the intercept and slopes of `x6` and `x7`. The quadratic version adds squared terms and their product |
| `RegionFeatures` | Estimates the direction of each predictor’s relationship with default within each group, shrinking estimates toward zero. It uses the estimated signs to orient `x6` and `x7` and prepares the requested tree or logistic inputs |
| `specs()`, `new_logistic()`, `new_tree()` | Define the search grid and construct the models |
| `score_split()` | Learns the groups and models on the training rows of a split and predicts its validation rows. For the hybrid, logistic log odds provide the starting prediction and boosting learns adjustments |
| `DevelopmentModel` | Fits one chosen configuration and applies its learned transformations, model, and classification threshold. The repeat checks use this class |
| `main()` and `save_table()` | Run five outer folds with three inner folds for tuning, summarize validation performance, and write the result tables |

#### The 66 Settings

Logistic regression tested three feature sets (regional linear, regional quadratic, aligned linear) at two values of `C` (0.1 and 1). Standalone XGBoost tested four feature sets (group indicators and interactions, added curves, aligned directions, or aligned directions plus all original predictors), four tree profiles, and 80, 180, or 360 trees. The hybrid tested two aligned feature sets, shallow or medium trees, and 10, 40, or 100 trees on top of the aligned logistic model with `C = 0.1`.

| Tree Profile | Depth or Leaf Limit | Learning Rate | Minimum Child Weight | L2 Penalty | Rows per Tree |
|---|---|---:|---:|---:|---:|
| Shallow | Depth 2 | 0.07 | 8 | 3 | 100% |
| Medium | Depth 4 | 0.045 | 8 | 5 | 85% |
| Deep | Depth 6 | 0.04 | 12 | 8 | 85% |
| Leafwise | 24 leaves | 0.06 | 10 | 4 | 90% |

#### Files From the Advanced Search

| File in `results/04_advanced_models/` | What It Records |
|---|---|
| `fold_scores.csv` | 330 validation rows, one per setting and outer fold, including the inner F1, chosen cutoff, and outer scores |
| `search_matrix.csv` | Ranks the 66 fixed settings by mean outer F1. The top row was the hybrid with all original predictors plus aligned features, shallow trees, and 40 boosting rounds (0.70552) |
| `nested_selection.csv` | Five selections for each of four searches. Selecting by inner F1 across all families gave mean outer F1 of 0.70400. Selecting within each family gave 0.70357 for logistic, 0.70260 for the hybrid, and 0.69033 for standalone XGBoost |
| `development_models.csv` | One candidate and cutoff per family, chosen by maximizing F1 on pooled predictions for development cases held out in each fold. These three settings feed the repeat checks |
| `logistic.joblib` | Original development fit of aligned linear logistic regression, `C = 0.1`, cutoff 30.64% |
| `xgboost.joblib` | Original standalone development fit with aligned and original features, depth 6, 80 trees, cutoff 33.89% |
| `offset_xgboost.joblib` | Original hybrid development fit with aligned features, trees of medium depth, 40 boosting rounds, cutoff 36.29% |

### 5.2 Checking Sensitivity to the Folds (`repeat_advanced_cv.py`)

`main()` refits the three selected configurations with two new assignments of cases to five folds (seeds 73 and 119). It retunes the classification threshold in each outer training set. These repeats test sensitivity to fold assignment on the same development cases.

| Model | Mean F1 for Seed 73 | Mean F1 for Seed 119 |
|---|---:|---:|
| Logistic regression (`repeat_scores.csv`) | 0.70474 | 0.70457 |
| Logistic regression + XGBoost (same file) | 0.70153 | 0.70179 |
| Standalone XGBoost (same file) | 0.69633 | 0.69682 |

### 5.3 A Smaller Standalone XGBoost Model (`compact_xgb.py`)

This stage tested whether a shallow tree ensemble could use risk within each group directly. For example, two cases with similar `x6` and `x7` values could receive different risk estimates if their groups had different default rates.

| Function or Class | Role |
|---|---|
| `GroupSummary.fit()` and `.transform()` | Learn the group directions and default rates. Each group rate is smoothed with ten cases’ worth of the overall default rate, then converted to log odds. The risk index adds those log odds to the sum of `x6` and `x7` after adjusting their signs |
| `training_features()` | Builds each training case’s features using the other four folds, so its own default label cannot enter its group rate or direction estimates |
| `tree()` and `split_scores()` | Test three predictor sets (directions, group rates, risk index), depths 1 through 3, and 60, 150, or 320 trees. The learning rates for those depths are 0.10, 0.07, and 0.04, with minimum child weights of 12, 15, and 20 |
| `CompactModel` | Fits a selected tree model on features learned through cross fitting and learns the group transformations for predicting new cases |
| `main()` and `repeat()` | Run the nested search over 27 settings, select the development candidate from pooled predictions for cases held out in each fold, and repeat validation on two new fold assignments |

| File in `results/04_advanced_models/` | What It Records |
|---|---|
| `compact_folds.csv` | All 135 evaluations (27 settings × five outer folds) |
| `compact_nested.csv` | The setting chosen by inner validation for each outer fold. Mean outer F1 was 0.70487, precision 0.66480, and recall 0.75137 |
| `compact_matrix.csv` | Average scores for each fixed setting. The risk index with depth 3 and 60 trees ranked first by mean outer F1 (0.70654) |
| `compact_model.csv` | The submission settings: risk index, depth 2, 60 trees, cutoff 0.342934. This selection maximized F1 using one cutoff on pooled predictions for cases held out in each fold. The matrix averages five scores obtained with a separate cutoff for each fold, so the two rankings can differ |
| `compact_xgboost.joblib` | Original fit of the selected compact model on the 12,000 development cases |
| `compact_repeats.csv` | Ten scores for the selected compact settings. Mean F1 was 0.70034 for seed 73 and 0.70440 for seed 119. Logistic regression had a slightly higher mean in both repeats |

### 5.4 Final Fit and Prediction (`submit.py`)

`main()` reads `compact_model.csv`, refits the compact model on all 15,000 labeled cases, and orders the 10,000 test cases to match the submission template. It saves the fit as `results/04_advanced_models/compact_xgboost_all_train.joblib`, reloads it, and verifies its labels against the submission. The file `solution.csv` in the project root contains 3,153 predicted defaults and 6,847 cases predicted to avoid default. The F1 scores above come from development cross validation.

## Reference (How the Fitted Models Were Saved)

The original scripts used `joblib.dump(..., compress=3)` to write fitted model objects as compressed binary data. The 12 archives cover one bundle of 15 baseline fits, six feature experiments, four development models, and the final model. For the final submission, `submit.py` reloaded the saved model with `joblib.load()` and checked that its predictions matched all 10,000 labels written to `solution.csv`. Current reruns save only the final fitted model.

## Project Support Files

`README.md` gives the run order and results locations. `requirements.txt` lists Python dependencies, and `.venv/` holds a local Python environment. `.git/` stores version history, `.gitignore` lists files Git should ignore, and `.DS_Store` stores macOS folder display settings.
