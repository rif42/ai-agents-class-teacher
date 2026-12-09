---
title: "Confusion Matrix"
description: "Precision, recall, and why accuracy lies on imbalanced data."
source: https://vizlearn.app/ai/ml-evaluation/confusion-matrix
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Confusion Matrix

A confusion matrix is a 2×2 table that splits a binary classifier's predictions into four counts (true positives, false positives, false negatives, true negatives) by crossing predicted labels against true labels. Metrics such as accuracy, precision, and recall are ratios computed from the table at a selected threshold; ranking and calibration metrics require additional information.

Single summary metrics can mask degenerate classifiers. On the forty cases below, a rule that raises no alarm on anybody scores 85% accuracy, one that alarms on everybody scores perfect recall, and one that alarms on the single highest-scoring case scores perfect precision. The first two ignore the scores altogether, and the third looks at only one case. Each is useless in practice, yet each posts a strong or perfect number on one metric. The confusion matrix exposes all three failures because it keeps all four counts visible instead of collapsing them into a single ratio.

## How a Confusion Matrix Works

A binary classifier does not hand you a decision directly. It outputs a **score** for each case, where higher values mean "more likely positive": logistic regression gives a probability, a tree gives a leaf frequency, and a neural net gives a softmax output.

Turning scores into binary predictions requires picking a threshold τ and raising an alarm whenever the score is at least τ. Because this threshold turns a ranking into hard predictions, the same trained model produces different confusion matrices at different values of τ.

Once a threshold is applied, every case carries two binary attributes: its true label and the model's prediction. Those two binary facts create four combinations, which form the confusion matrix:

- **TP:** actual positive, and the model alarmed. Caught.
- **FP:** actual negative, and the model alarmed. A false alarm.
- **FN:** actual positive, and the model stayed quiet. A miss.
- **TN:** actual negative, and the model stayed quiet. Correctly left alone.

The animation shows this construction directly on a horizontal score axis: actual positives sit above the line, actual negatives sit below it, and scores increase left to right. Dropping the threshold τ as a vertical line divides the strip into four quadrants, which slide without crossing straight into the four cells of the table. The matrix is a direct count of those four regions.

Three ratios summarize different subsets of the table:

- **Accuracy** = (TP + TN) / n: the correct cells (lying on one diagonal, depending on axis order).
- **Precision** = TP / (TP + FP): the alarms column. Of everything flagged, what fraction was positive?
- **Recall** = TP / (TP + FN): the actual-positive row. Of all true positives, what fraction was caught?

Precision never looks at TN. Recall never looks at FP or TN. Accuracy looks at all four but cannot tell a miss from a false alarm. Each ratio discards part of the table, and the part it omits is where it can mislead.

## Confusion Matrix Step by Step

The default run holds 40 hold-out cases: 34 actual negatives and 6 actual positives, so the positive rate (the **prevalence**) is 15%. The six positives scored 0.93, 0.81, 0.64, 0.55, 0.34, and 0.19. Nine of the negatives scored 0.20 or higher, topping out at 0.88; the other twenty-five are all below 0.18. The threshold starts at τ = 0.50.

**Sort the four cells.** Four positives clear 0.50 (0.93, 0.81, 0.64, 0.55), so **TP = 4**. Two do not (0.34, 0.19), so **FN = 2**. Three negatives clear it (0.88, 0.72, 0.52), so **FP = 3**, and the remaining thirty-one remain on the left: **TN = 31**. A single threshold produced both kinds of error at once. Moving the threshold can change either count; some threshold intervals add only positives or only negatives.

**Read the three ratios.** Accuracy is (4 + 31) / 40 = **0.875**. Precision is 4 / 7 = **0.571** (of the seven alarms raised, four were positive). Recall is 4 / 6 = **0.667** (of the six positives, four were caught). The same model produces three distinct ratios, and hearing only one hides the other two.

**Raise τ past every score.** Nobody is alarmed: TP = FP = 0, FN = 6, TN = 34. Recall is 0.000, precision is undefined (see Edge Cases), and accuracy is 34 / 40 = **0.850**. That equals 1 − prevalence because classifying every case as negative gets the entire negative class right. Even without using scores or threshold logic, this trivial rule lands only 2.5 percentage points behind the real classifier in accuracy.

**Walk τ down, one positive at a time.** Lowering τ across this fixed dataset traces the tradeoff across all three metrics:

| τ | TP | FP | precision | recall | accuracy |
|---|---|---|---|---|---|
| 0.93 | 1 | 0 | 1.000 | 0.167 | 0.875 |
| 0.81 | 2 | 1 | 0.667 | 0.333 | 0.875 |
| 0.64 | 3 | 2 | 0.600 | 0.500 | 0.875 |
| 0.55 | 4 | 2 | **0.667** | 0.667 | **0.900** |
| 0.34 | 5 | 5 | 0.500 | 0.833 | 0.850 |
| 0.19 | 6 | 9 | 0.400 | **1.000** | **0.775** |

Tracking the FP column explains how the metrics move. The first catch is free: no negative scores above 0.93, so precision is 1.000 on a model that has found one case in six. The fourth catch is also free, which is why precision goes *up* from 0.600 to 0.667 at τ = 0.55. The fifth costs three false alarms, and the sixth costs four more. The price of each additional catch escalates because the remaining positives carry lower scores, where negatives are concentrated.

**Drop τ to 0 and alarm on everybody.** Recall is 1.000. Precision is 6/40 = **0.150**, which always equals the prevalence when every case is flagged, because the fraction of flags that are positive equals the fraction of the dataset that is positive. Accuracy is also 0.150.

**The verdict.** Accuracy peaks at 0.900 around τ = 0.55, returns to the do-nothing model's 0.850 by τ = 0.44, and first falls below it at τ = 0.38. From there it touches 0.850 once more, at τ = 0.34, and never beats it again. The threshold that misses nobody reports an accuracy of 0.775, worse than a model that does nothing at all, while representing the highest threshold that catches every positive case (lower thresholds also catch them). Optimizing for accuracy alone would ship a threshold that misses two of six positives.

## Why Every Single Metric Can Be Gamed

Three degenerate rules illustrate how each metric can be maximized in isolation:

| The "model" | It wins | It scores |
|---|---|---|
| Alarm on nobody | accuracy | 0.850 = 1 − prevalence |
| Alarm on everybody | recall | 1.000, with precision = prevalence |
| Alarm on the top-scoring case only | precision | 1.000, with recall 0.167 |

None of these is an adversarial edge case; each reflects a failure mode people deploy unintentionally. "Our fraud model is 99.7% accurate" can be produced by returning `False` when fraud is 0.3% of transactions. Lowering the prevalence control to 2 positives in 36 cases raises the do-nothing accuracy to 0.944 without changing a line of classifier code, because the *data* changed.

Accuracy breaks down on imbalanced datasets because of class balance rather than classifier behavior. The rarer the positive class, the more accuracy reflects dataset prevalence instead of model quality.

Two properties of these ratios explain why no single metric suffices:

**Recall is monotone in τ; precision is not.** Lowering the threshold can only move cases from predicted negative to predicted positive, so TP can only rise and FN can only fall; recall never decreases. Precision has both a numerator and a denominator growing as τ drops, and which grows faster depends on whether the next case crossing τ is positive or negative. That is why the table above shows precision dropping overall yet rising at τ = 0.55, and why a precision-versus-recall curve forms a sawtooth rather than a smooth slope.

**Accuracy weights the two errors equally by count, regardless of real-world cost.** In this dataset, one FN and one FP each cost 1/40 of the accuracy score. In cancer screening, a miss sends a patient home untreated while a false alarm triggers a follow-up test. Because those errors carry unequal costs and no single summary ratio encodes that difference, reporting all four counts keeps the full picture visible.

## How to Actually Pick a Threshold

Turning error costs into a threshold decision works best as a constrained problem: set a floor on the metric tied to the error you cannot tolerate, then maximize the other metric among the thresholds that clear that floor.

Screening is a standard example. Because a miss sends someone home sick, put the floor on recall: *recall ≥ 0.80, and among the thresholds that clear it, take the highest precision.* On the sweep table above, two stops clear the floor (τ = 0.34 at recall 0.833 and τ = 0.19 at recall 1.000). Between those two, τ = 0.34 has the higher precision, 0.500 against 0.400, yielding five of six caught, five false alarms, and one miss. Flipping the constraint for a system feeding a human reviewer (*precision ≥ 0.65, then maximize recall*) selects τ = 0.55 from the same table.

This procedure avoids asking which single metric is best or comparing precision and recall directly, and it makes the policy auditable: stakeholders can debate the floor in domain terms rather than statistics. What the matrix cannot do is invent that floor. The constraint comes from the real cost of a miss versus a false alarm.

## Edge Cases

- **No alarms at all (TP + FP = 0).** Precision is 0/0, which is *undefined* rather than zero. The lesson's precision readout prints an em dash instead of a number. Reporting 0.00 misstates the outcome: it implies the model raised alarms that were all wrong, when it raised none. `sklearn` returns 0.0 with a warning; treat that warning as meaningful.
- **No actual positives (TP + FN = 0).** Recall is undefined for the same reason. This lesson's config keeps at least two positives so this cannot happen here, though a small held-out fold in cross-validation can hit it.
- **A score equal to τ.** The convention here is `p >= tau`, so a tie triggers an alarm, whereas `p > tau` moves that case from TP to FN (or FP to TN). All 58 available scores in this lesson are distinct so cases never tie with one another, though setting τ equal to a score still produces equality. Real scores often clump on round values where the two conventions disagree on many cases, so state which inequality you use.
- **F1 as a combined summary.** F1 is the harmonic mean of precision and recall, 2PR/(P+R). It is harder to game than either ratio alone: alarming on everybody here gives F1 = 0.261 and alarming on the top case only gives 0.286, against 0.615 for the classifier at τ = 0.50. Even so, F1 never looks at TN and weights misses and false alarms equally by construction, making it a summary default rather than an answer to error-cost tradeoffs.
- **Specificity, the fourth ratio.** TN / (TN + FP) is recall's mirror image on the negative row. Its denominator is the entire negative class, which on imbalanced data can look flattering: at τ = 0.19 above, specificity is 25/34 = 0.735 while precision on the same nine false alarms is 0.400. Because precision never sees TN, the two ratios can give opposing impressions of one model.
- **`sklearn` orders the axes differently.** `confusion_matrix(y_true, y_pred)` orders both axes by label, so with 0/1 labels you get `[[TN, FP], [FN, TP]]` (negatives first, putting correct predictions on the main diagonal). This lesson puts the positive row on top and the positive column on the right so each cell sits under its quadrant on the score axis, placing TP and TN on the anti-diagonal. The four numbers are identical; always check axis order before reading a confusion matrix.

## Common Mistakes

- **Reporting accuracy without prevalence.** An accuracy number with no class balance beside it is uninterpretable. At 30% prevalence, a never-alarm baseline scores 70%; at 95% prevalence it scores 5%. An 85% score exceeds those two baselines, but equals the never-alarm baseline at this lesson’s 15% prevalence. Always publish n and the positive rate next to the score.
- **Treating recall as the safe metric.** Optimizing for recall alone because misses are expensive can end at τ = 0, where recall is 1.000 while 34 of 40 alarms are false. Recall alone cannot detect that a classifier flags everything; pair it with precision or specificity.
- **Believing the threshold is part of the model.** The threshold is a business decision layered on top of a ranking, and it is usually the cheapest parameter in the pipeline to change. If precision is too low, raising τ and accepting more misses may fix the operating point without retraining the model.
- **Comparing two models at whatever threshold each happened to ship with.** Model A at τ = 0.5 versus model B at τ = 0.3 compares two complete operating points and mixes ranking quality with threshold choice. Compare models at matched recall, at matched precision, or across the full threshold range.
- **Reading a matrix without checking n.** TP = 4 means something different out of 6 positives than out of 6,000. The four counts are absolute, whereas every ratio hides the denominator that produced it.

## A Note on Simplification

The scores and labels here are designed rather than exported from a trained classifier, so the threshold sweep lands on numbers you can verify by hand. How scores are produced is covered in other lessons; this one takes `(y_true, y_score)` as its input, matching `sklearn.metrics`, with the model treated as given throughout.

Real evaluation adds machinery omitted here. There is one fixed 40-case hold-out set and no cross-validation, so precision and recall estimates carry wide sampling uncertainty. Everything is binary; multi-class problems produce a k×k matrix where precision splits into per-class and averaged variants that disagree with each other. Scores are uncalibrated, so a score of 0.9 does not imply a 90% probability of being positive. Finally, no cost matrix is modeled: in practice, choosing τ requires pricing misses against false alarms in domain units that no summary metric supplies on its own.
