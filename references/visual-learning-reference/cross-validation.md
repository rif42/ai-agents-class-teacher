---
title: "Cross-Validation"
description: "Rotate k folds of held-out data so every point gets scored as unseen."
source: https://vizlearn.app/ai/ml-evaluation/cross-validation
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Cross-Validation

Cross-validation estimates how well a model performs on unseen data by splitting the dataset into k nearly equal folds, training k times, holding out a different fold each round, and averaging the k test scores. Every row is held out once, so the score no longer hangs on which rows you happened to draw for a single test set.

A small example shows why that matters. Take 20 photos of 20 animals and a 1-NN classifier, which labels a new photo by copying the label of the closest photo it has already seen. Hold out four of the twenty, fit on the other sixteen, and score. One split gives 1.00; holding out four different photos gives 0.25 with the same data, model, and code. Only the draw changed.

## How Cross-Validation Works

The naive protocol has one step and one hidden assumption. You hold out 20% of your data, fit the model on the remaining 80%, and report accuracy on the held-out part. That treats the score as a property of the model alone, when it reflects both the model and the particular rows drawn. On a small dataset, the draw can dominate.

Over 400 different random 80/20 splits of these same twenty photos, the reported accuracy has a standard deviation of **0.2005** and lands anywhere in {0.25, 0.50, 0.75, 1.00}. On 140 of those 400 splits (35% of the time), it reports 1.00 for a dataset whose leave-one-out accuracy is 80% (not a known population accuracy). When an evaluation reports a perfect score once every three tries on a model that is wrong one time in five, the estimate carries substantial split variability.

Cross-validation removes the random choice of which rows get tested. Shuffle the rows once, cut them into k contiguous blocks, and let each block take a turn as the test set. Every row sits in the test set once, so across the whole run there are n predictions regardless of k, and each prediction comes from a model trained without that row. The reported number is the average of the k fold scores; when the folds are the same size, that equals the fraction of the twenty photos predicted right by models that had not seen them.

One source of split variation remains. Every row is tested, so *who* gets tested is no longer a draw, but *what each row is tested against* still is: photo #4's prediction comes from a model trained on the sixteen rows outside #4's fold, and which sixteen those are still depends on the shuffle. A k-fold score is therefore still sensitive to the split at finite k. In this deterministic example, k-fold is steadier than a single split and tends to get steadier as k rises, though not at every step; at k = n, the partition-shuffle residue disappears.

As k rises, two quantities move in opposite directions.

The **estimate** tends to get steadier. Over the same 400 splits, the standard deviation of the cross-validation score falls from 0.0685 at k = 2, to 0.0351 at k = 5, to 0.0186 at k = 10, and to **0.0000** at k = 20. The drop is not guaranteed at every step: in between, it climbs back to 0.0356 at k = 13. At k = 20 there is one photo per fold, leaving nothing for the shuffle to rearrange, so every split id produces the identical answer and the split selector no longer changes the score.

The **individual fold scores** go the other way. Their standard deviation *rises* over the same range: 0.1009, 0.1837, 0.2769, and 0.4000 at k = 20, where a fold holds one photo and can only score 0.00 or 1.00. The spread across folds is therefore not the error bar of the cross-validation score; it moves in the opposite direction. Writing `0.80 ± 0.40` from a leave-one-out run is a common misuse of these numbers, and the error grows as k increases.

This lesson calls the model **1-NN** rather than "k-NN" to avoid a naming collision: the `k` in k-fold counts folds, while the `k` in k-nearest-neighbours counts neighbours. They are unrelated quantities that often appear in the same sentence.

## Cross-Validation Step by Step

The default run uses 20 photos (10 cats and 10 dogs), 1-NN, `k = 5`, and split #8. Split #8 was chosen because its first fold scores 1.00 and its second scores 0.25.

1. **The data.** Twenty labelled photos, ten of each class, plotted by two features. Nothing is hidden yet. 1-NN has no parameters to fit; training stores the sixteen photos it receives, keeping the focus on the splitting protocol.
2. **Hold out fold 1.** Photos **#2, #12, #13, #15** are hidden; the other sixteen become the model. This is an ordinary single train/test split.
3. **Four predictions.** #2 finds #6 (a cat, 2.50 away): right. #12 finds #16: right. #13 finds #19: right. #15 finds #9: right.
4. **Report.** Four out of four: **1.00.** A single-split workflow stops here and reports 1.00.
5. **Rotate to fold 2.** Those four were one of five possible test sets. Now **#1, #4, #7, #8** are hidden instead, and the model is refitted on the other sixteen (including the four just tested).
6. **Four more predictions.** #1 (a dog) finds #10 (a cat, 2.92 away): wrong. #4 (a cat) finds #5 (a dog): wrong. #7 (a dog) finds #15 (a dog): right. #8 (a cat) finds #9 (a dog): wrong.
7. **Score.** One out of four: **0.25.** Nothing changed except which four rows were hidden, yet the reported accuracy moved by 0.75.
8. **Folds 3, 4, 5.** The same rotation runs three more times: 0.75 (only #10 missed), then 1.00, then 1.00.
9. **The spread.** Five folds produce five valid single-split scores on one axis: **1.00, 0.25, 0.75, 1.00, 1.00**. Any one of them is a defensible single-split "test accuracy", and they disagree by 0.75.
10. **The mean.** Every one of the twenty photos was held out once and the five folds are the same size, so the average of those five fold scores is 16 of 20 = **0.800**. The ledger shows this directly: after the last fold, each of the twenty columns holds one coloured cell (sixteen green, four red).

Switching the split to **#34** changes the individual folds: the first fold now scores **0.25**, while the five-fold score remains **0.800**. The single-split score shifted by 0.75, whereas the five-fold estimate did not move.

## Why More Folds Cost More and Buy Less Than You Think

The compute cost is k model fits, each on roughly n(1 − 1/k) rows, and n predictions in total. Raising k increases the number of fits linearly and grows each training set slightly. Leave-one-out (k = n) sits at the extreme: twenty fits here, or twenty hours for a model that takes an hour to train.

The stability gain tapers off quickly. Going from k = 5 to k = 10 cuts the estimate's standard deviation from 0.0351 to 0.0186 on this data. Going to k = 20 brings split-to-split standard deviation to zero, though zero here means only that the split id no longer changes the partition; sampling error from the 20-row dataset remains. Five and ten folds are standard defaults because they sit near the knee of that trade-off curve.

Unequal fold sizes introduce an averaging detail when k does not divide n. At k = 3 on twenty photos, the folds hold 7, 7, and 6 rows; the unweighted mean of the three fold scores is **0.754**, while the pooled rate (total correct over total rows) is **0.750**. `cross_val_score` returns the k fold scores as an array, and `.mean()` computes the unweighted value. Both numbers are valid answers to slightly different questions, and the lesson prints both when they differ.

## Edge Cases

- **k does not divide n.** Fold sizes differ by one; the first `n % k` folds take the extra row. The unweighted fold-score mean and the pooled rate can then disagree (0.754 vs 0.750 at k = 3 here), and `cross_val_score(...).mean()` reports the unweighted mean.
- **k = n (leave-one-out).** Every fold score is 0 or 1, the split id becomes irrelevant, and the estimate stops changing across splits. In practice it requires n model fits, which becomes expensive on larger datasets or slower models.
- **k = 2.** Each model trains on half the data, so each fit has less training data than a final model fitted on all rows; its performance is not guaranteed to be worse in every run. The estimate is pessimistic on average (0.7609 over 400 splits here, against the 0.800 that leave-one-out reports), which is the bias half of the bias–variance trade-off in cross-validation.
- **Grouped data.** When several rows describe the same underlying subject (two photos of one pet, several visits by one patient, or consecutive frames of one video), a random split puts siblings on both sides. Use `GroupKFold`, which splits by group instead of by row. It cannot make more folds than there are groups.
- **Unstratified folds with rare classes.** Under a random shuffle, a small fold can end up holding only one class, making accuracy on that fold unhelpful. `StratifiedKFold` keeps each fold's class proportions as close to the overall dataset as the counts allow (a class with fewer rows than folds still misses some folds) and is the standard default for classification.
- **Time series.** Shuffling destroys temporal ordering, so standard k-fold trains on future observations to predict the past. Use forward-chaining splits (`TimeSeriesSplit`) instead.

## Choosing a Splitter: KFold vs StratifiedKFold vs GroupKFold

Each case above depends on one question to answer before picking `k`: what does one row represent?

| One row is | Split with | Because |
|---|---|---|
| an independent observation | `KFold` | there is nothing to preserve |
| an independent observation, one of several classes | `StratifiedKFold` | a fold holding one class scores nothing meaningful; this is also what `cross_val_score` uses for a classifier |
| one measurement of a subject that appears several times | `GroupKFold` | siblings on both sides of the split is leakage, not evaluation |
| a point in time | `TimeSeriesSplit` | shuffling trains on the future |
| scarce, and you need an uncertainty | repeated k-fold | the honest spread is across runs, not across folds |
| feeding a hyperparameter search | nested CV | the number you report must not be the number you optimised |

## Common Mistakes

- **Reporting a single split.** A single split conflates model quality with split luck. Report the k-fold score, and show the fold range beside it as a spread rather than an error bar.
- **Treating fold spread as an error bar.** `0.80 ± 0.40` from a leave-one-out run is misleading because single-item fold scores can only be 0 or 1. Fold variance tends to grow with k while the estimate's variance tends to shrink. To measure split uncertainty, use repeated cross-validation (several full runs under different shuffles) and report the spread of the *run scores*.
- **Ignoring leakage.** Try the second dataset: 20 photos of only 10 animals, two shots each. Random 5-fold reports **1.000** because 18 of the 20 test photos have their twin in the training set, and 1-NN matches it (paired examples are much closer in the designed features, with the illustrated distance ratio of 2.24). Switching to `GroupKFold` on the same data, same k, and same split reports **0.500**, matching a coin flip. Raising k does not fix leakage: leave-one-out on that dataset still scores 1.000 because each photo's twin stays in the training set.
- **Fitting preprocessing outside the loop.** Scaling, imputing, or selecting features on the full dataset before splitting leaks test-fold information into the training statistics. Put every fitted preprocessing step inside a `Pipeline` and cross-validate the pipeline as a unit.
- **Tuning on the same folds you report.** Choosing the best of thirty hyperparameter settings by cross-validated score makes that score optimistic because you selected on it. Use a nested loop: an inner cross-validation to choose parameters, and an outer one to report performance.

## A Note on Simplification

This lesson runs standard k-fold cross-validation (sklearn fold sizing, unweighted mean, and group-aware splitting) on a small setup: a 20-row two-feature dataset, a 1-NN model, and accuracy as the sole metric. Twenty rows makes split variability obvious; on 100,000 rows, a single split is far steadier and cross-validation is used primarily for model selection.

Production evaluations commonly add three layers. **Stratification:** neither dataset here is stratified, so at k = 10 a fold can hold two photos of the same class; `StratifiedKFold` is the classification default, which would have muted the split variance shown in this lesson. **Repeated cross-validation:** running the full k-fold procedure under several shuffles and reporting the spread of run scores measures split sensitivity rather than providing a complete confidence interval for population performance, since repeated runs share the same data. **Nested cross-validation:** the outer loop reports while the inner loop tunes, keeping the published score separate from selection.

The metric is also simplified. Accuracy fits this balanced 10/10 dataset, whereas real metric choice depends on error costs and deployment prevalence; on imbalanced data, teams replace accuracy with precision, recall, F1, or ROC-AUC, all of which cross-validate the same way.
