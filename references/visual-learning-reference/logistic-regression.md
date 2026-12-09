---
title: "Logistic Regression"
description: "Squash a score through the sigmoid into a probability, then classify."
source: https://vizlearn.app/ai/classical-ml/logistic-regression
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Logistic Regression

Logistic regression is a linear classifier that reports its confidence. It scores an input with the same dot product every linear model uses, z = w·x + b, squashes that score through the sigmoid σ(z) = 1/(1+e^−z) into a probability between 0 and 1, and classifies by whether p ≥ 0.5. Training picks (w, b) by minimizing cross-entropy, also called log loss.

*Where* the model decides and *how sure* it is are controlled separately. Doubling both w and b works like turning up the contrast on a photograph: gray pixels off the outline snap toward black or white, while the outline stays fixed. The decision boundary is that outline; the sigmoid sets the contrast, and cross-entropy measures whether sharper contrast reduces error.

## How Logistic Regression Works

Each prediction takes three arithmetic steps, followed by the loss calculation.

The score comes first: z = w·x + b, one multiply-add per feature. This is the same first step as a linear classifier or perceptron. Values like z = 1 or z = −3 rank points along the normal vector, but they have no probability scale.

The sigmoid supplies that scale. σ(z) = 1/(1+e^−z) maps any score into (0, 1): a large positive z lands near 1, a large negative z near 0, and z = 0 lands on ½. The output is read as P(class = + | x). The verdict is a threshold, [p ≥ 0.5], which fires whenever z ≥ 0, so the set of inputs where the verdict flips is the straight line w·x + b = 0. Applying the sigmoid changes the output range without changing the geometry: logistic regression remains a linear classifier.

Confidence has a geometry as well. Because p depends on x only through z, every point at the same *signed* distance from the boundary gets the same probability (mirror-image points on opposite sides get p and 1 − p). The "unsure zone" where p ∈ [0.25, 0.75] is a straight strip of width 2·ln3/‖w‖ centered on the boundary. Growing ‖w‖ narrows the strip, so predicted probabilities saturate faster as you move away from the line.

Cross-entropy prices each prediction. It charges a training point −ln p if its label is + and −ln(1−p) if its label is −: confidently right costs close to 0, hesitantly right costs a moderate amount, and confidently *wrong* costs without bound, because −ln p diverges as p approaches 0 on a point whose label is +. The mean of these losses, the NLL, is the quantity training minimizes.

## Logistic Regression Step by Step

The default run uses ten labeled points (five +, five −), pose w = (1, 1), b = 0 (so z = x₁ + x₂), and query x = (1, 0). One + point at (−1, −2) sits *inside the − cluster*, placed so that no straight line can classify all ten points correctly. Call it the objector.

1. **Setup.** The ten points and the query appear. A linear classifier answers + or −; logistic regression outputs a probability in between.
2. **Score.** z = 1×1 + 1×0 + 0 = 1, a raw dot product with no probability scale.
3. **Squash.** p = σ(1) = 0.73. The sigmoid inset plots the query on the curve, with z on the horizontal axis, p on the vertical, and ½ at z = 0.
4. **Threshold.** [p ≥ 0.5] outputs +, with a stated 73% confidence. (Whether that number reflects real data support is a separate question addressed below.)
5. **Boundary.** Every x with p = 0.5 forms the straight line x₁ + x₂ = 0.
6. **Field.** The plane tints by probability, fading to neutral at the boundary. The p ∈ [0.25, 0.75] band is 1.55 units wide. The objector at (−1, −2) gets an error ring: a + point with p(+) = 0.05.
7. **One bill.** The solid + point at (2, −1) has z = 1 and p = 0.73, so it pays −ln(0.73) ≈ 0.31.
8. **The objector's bill.** −ln p ≈ 3.05 with p ≈ 0.047 (shown rounded as 0.05), about ten times the solid point's loss. This asymmetry defines log loss: right answers pay little, while confidently wrong answers grow unboundedly expensive.
9. **The total.** All ten losses average to NLL = 0.374, with the objector's 3.05 accounting for most of the total.
10. **The experiment.** Scaling (w, b) → (2w, 2b) doubles every z, so the boundary (the set where z = 0) does not move. The unsure band halves to 0.78 units, the weight vector doubles, every point slides outward along the fixed sigmoid curve, and the query's confidence rises 0.73 → 0.88.
11. **The verdict.** Repricing every point shows the tradeoff. Nine points get cheaper (the solid point falls 0.31 → 0.13), while the objector's loss jumps 3.05 → 6.00, pushing total NLL up from 0.374 to 0.617. Higher contrast lost because log loss penalizes increasing confidence on a misclassified point without bound.
12. **Done.** The inability to fit all ten points is a geometric theorem: the objector lies inside the triangle of three − points, (−1, −2) = ¼(−3, 1) + ¼(1, −3) + ½(−1, −3), so under *any* (w, b) its score is trapped between theirs and at least one point is misclassified. The conflicting labels prevent the strictly separating runaway shown next. In general, a finite unregularized optimum also requires ruling out quasi-separation and parameter non-identifiability; nonseparability alone is not enough.

The **Separable** preset moves the objector to (1, 1) and reruns the same experiment. With no objector, NLL falls 0.082 → 0.019 at ×2 and 0.002 at ×4, illustrating the separation theorem: every margin is positive, so *every* doubling lowers NLL and no finite (w, b) is optimal. The weights diverge toward infinity while the boundary stays fixed. On screen, the unsure band collapses to a sliver, every point assigns its own label a probability of 0.98 or more, and the decision line stays where it started.

## Why Scaling (w, b) Cannot Move the Boundary

Replacing (w, b) with (kw, kb) for any k > 0 multiplies every score by k, producing kz. Because kz keeps the sign of z, the set z = 0 is unchanged, every class verdict is unchanged, and only the steepness of σ on each side changes. Accuracy therefore cannot tell the two poses apart: on the default data, ×1 and ×2 classify every point identically. Only the loss ranks them, and it does so by how hard they penalize the point they get wrong.

This also explains why separable data breaks the unregularized training objective. With no wrong-side point to push back, the loss rewards increasing contrast forever, and gradient descent pushes ‖w‖ toward infinity chasing a limit that no finite parameter vector attains. Regularization adds a penalty on parameter magnitude and can yield a finite optimum under suitable conditions; a solver's numerical stopping rule remains separate. Where (w, b) comes from during optimization is covered in the gradient-descent lesson; this loss surface is the objective it descends.

One caveat on interpreting the probabilities: σ's confidence grows with distance from the boundary, not with data density. The **Far corner** recipe places the query at (5, 5), far from every training point, and the model reports p > 0.99. A linear scorer has no "none of the above."

## Edge Cases

- **A query on the boundary** (try x = (0, 0), the **On the fence** recipe): z = 0 and p = 0.50. The threshold [p ≥ 0.5] answers + by convention; the model assigns equal odds to both classes.
- **w = (0, 0)** is rejected by the input panel: with no direction, p = σ(b) everywhere and there is no boundary to draw.
- **A small ‖w‖** can make the unsure band wider than the visible plane, clipping the band lines out of frame. That pose is valid; its probabilities change gradually across the plane.
- **Any pose that strictly separates its data** triggers the runaway ending. The condition is "every margin positive," a property of pose plus data rather than a dataset label; on the **Separable** set, poses other than the preset's trigger it too. On the default set no pose can, because the objector lies inside the − cluster.
- **A wrong-side point far from the line** dominates the total loss on its own; one such point can anchor the optimum, as the default run demonstrates.

## Common Mistakes

- **Expecting a curved boundary because σ is nonlinear.** The sigmoid is nonlinear in z, while z is linear in x. The boundary is w·x + b = 0, a straight line at every scale of (w, b).
- **Reading p as evidence-backed probability.** p = 0.99 means "far from the boundary on the + side," not "the model has seen many training points here." Distance is all σ sees.
- **Ranking models by accuracy during training.** Accuracy is invariant under scaling (w, b) and flat almost everywhere; log loss distinguishes poses and provides gradients. Train on the loss and report accuracy afterward.
- **Using squared error for classification.** MSE on sigmoid outputs produces small score gradients on confidently wrong points when the sigmoid saturates, slowing correction on the errors training needs to fix most. Cross-entropy avoids that stall by penalizing confident mistakes without bound.
- **Forgetting regularization on separable data.** Without a penalty on ‖w‖, the optimizer chases the runaway and the weights grow without bound while the decision boundary does not improve.
