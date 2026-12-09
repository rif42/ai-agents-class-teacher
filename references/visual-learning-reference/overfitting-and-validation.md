---
title: "Overfitting & Validation"
description: "Fit polynomials of rising degree and watch train and test error split into a U-curve."
source: https://vizlearn.app/ai/ml-evaluation/overfitting-and-validation
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Overfitting & Validation

Overfitting occurs when a model stops learning the underlying pattern in the data and starts memorizing the specific sample it was trained on. Validation detects this behavior: hold part of the data back, keep it out of fitting, and score the model on that held-out set. The gap between training error and held-out error is the diagnostic.

Training error is the objective the fit minimizes, so at the exact optimum it cannot increase as you enlarge a nested, unregularized hypothesis class, even after the model stops generalizing. In this lesson you fit nine polynomials of growing degree to the same ten noisy points. By the end, the model with a *perfect* training score is 899 times worse on unseen data than the model validation selects.

## How Overfitting Happens

The data comes from `y = 0.8·sin(πx)` over x ∈ [−1, 1], plus Gaussian noise on every measurement. The **pattern** repeats across draws: every future sample from this process follows the same curve. The **noise** does not: the particular offset on point 6 belongs to this sample alone and need not recur in another draw.

A polynomial of degree *d* has *d+1* coefficients, so degree serves as this lesson's capacity control (analogous to tree depth, layer width, or training duration in other models). At degree 1, the fit is restricted to a straight line and misses the shape of the curve; both training and held-out errors are high, which is underfitting. Because the interval spans one full period of the sine wave, the true curve falls, crosses zero at the origin, and rises again as an S-shape with two turning points, odd about the middle. A cubic is the lowest-degree polynomial that can represent that shape, so degree 3 matches the pattern with little spare capacity.

At degrees 5, 6, and 7, the extra coefficients have no remaining pattern to capture, so they fit the only residual left in the training set: noise. The curve begins bending toward individual training points. Training error keeps falling because those detours reduce the distance to the training points, while held-out error rises because the held-out points do not share the same noise offsets.

With ten training points and a degree-9 polynomial, there are ten coefficients for ten constraints, so a unique curve passes through every training point. Least squares finds it, giving a training error of `0.0000`. To pass through all ten points, the curve swings to a peak of ±353 between them, far outside the plot range, where the held-out points lie.

**The curve is not penalized for being wiggly in itself.** It incurs error because its wiggles fit only the noise in this sample. When the noise is turned off, degree 9 is not penalized.

## Overfitting and Validation Step by Step

The default run uses ten training points and ten held-out points, both drawn from the same process with σ = 0.25. Each degree takes two beats: fit the polynomial on the training half, then score that same curve on the validation half. The stems drawn from each point to the curve are the squared residuals averaged into the error. They are **vertical** rather than perpendicular, because the model predicts y from x and only error in y enters the loss. (Perpendicular distance corresponds to a different objective, covered in the PCA lesson.)

**Degree 1.** A straight line. Training error is 0.2711 and held-out error is 0.1367. Both errors are high because a line cannot bend to match the underlying process.

**Degree 2.** The error changes little: 0.2482 training and 0.1335 held out. A parabola is symmetric about its vertex whereas this S-curve is antisymmetric about the origin, so this sample gains little from the extra coefficient (though a quadratic term can still affect a noisy fit).

**Degree 3.** Both errors drop sharply: training 0.0703, held-out **0.0305**. This is the minimum of the held-out curve and the model validation selects. The fitted curve tracks the process rather than individual points.

**Degree 4.** Training error falls to 0.0665, as expected because a degree-4 polynomial can reproduce any degree-3 polynomial. Held-out error *rises* to 0.0475. From this degree onward, further training improvements come at the expense of held-out accuracy.

**Degrees 5 through 7.** The divergence widens. Training error drops through 0.0543, 0.0501, and 0.0483. Held-out error climbs through 0.0583, 0.0860, and 0.1549, reaching five times the error of degree 3 while training error continues to fall.

**Degree 8.** Training error is 0.0437 and held-out error jumps to **1.2059**. The curve peaks near ±29, leaving the plot to reach individual training points.

**Degree 9.** Ten coefficients fit ten points. Training error hits **0.0000** as the curve passes through every training point, while held-out error reaches **27.4512**.

**The verdict.** Selecting on validation ships degree 3 at 0.0305 held-out error. Selecting on training error ships degree 9 at 27.4512 held-out error. On the same data and fitting code, changing only which score selects the model produces a model 899× worse on unseen data, even though it scored best on the training set.

## Why Training Error Cannot Choose the Model

Monotonicity is an algebraic property of nested model classes. Every degree-*d* polynomial is also a degree-*(d+1)* polynomial with a leading coefficient of zero, so the optimal degree-*(d+1)* fit is always at least as accurate on the training set as the optimal degree-*d* fit. This holds on every dataset and at every noise level.

A score that can only move in one direction provides no signal for choosing model capacity. A falling training loss shows that the optimizer is reducing the training objective; it does not tell you whether the model generalizes better than a simpler alternative, whether in this polynomial fit or in a neural network with a hundred million parameters.

Held-out error has no monotonicity guarantee, which is what makes it informative. Because validation points are excluded from the objective, the fitting procedure cannot adapt to them; when held-out error rises, generalization has degraded.

The cost is data. Holding out ten points leaves fewer examples for fitting, which is why standard practice uses k-fold cross-validation so every point serves in validation once without permanently reducing the training set.

## Three Experiments, Three Misreadings

Three presets in the config panel alter the setup in different ways, and each rules out a common misreading.

**Tiny sample (8 points).** Training error reaches zero at degree 7 instead of 9, and that model scores 0.8869 held out (fifteen times the best). Exact interpolation occurs at *n − 1*, one less than the sample size, so excessive capacity depends on sample size rather than a fixed degree.

**More data (20 points).** With the same noise and degree 9, the error ratio drops from 899× to 1.5× worse than the best model, and the curve stays inside the plot. Ten coefficients cannot interpolate twenty points, so the fit must follow the trend. Capacity is excessive only *relative to the amount of data*.

**Noise-free (σ = 0).** Every point lies on the true curve. The U-shape disappears: held-out error reaches the floor at degree 5 and stays there, and degree 9 incurs no penalty. In this experiment, overfitting comes from memorizing noise; removing the noise removes that source of error.

This result is specific to the experiment, not a general rule. Noise is one cause of overfitting, not the only one. A high-degree polynomial fitted to noiseless points can still oscillate between them: this is Runge's phenomenon, which depends on node placement rather than measurement error. It stays mild here because of the sine function, these sample locations, and the limited degree range, though evenly spaced nodes do not prevent Runge's phenomenon in general. Held-out error remains the diagnostic that distinguishes these cases.

## Edge Cases

- **Degree = n − 1 (exact interpolation).** The fit passes through every training point and the training error is 0 to floating-point precision. For distinct input x values, interpolation can fit any target values, so zero training error alone cannot distinguish signal fitting from noise fitting.
- **Degree ≥ n.** Never generated here. The system is underdetermined (infinitely many curves pass through the points), and the returned curve would depend on the solver rather than the data. The sweep stops at `min(9, n − 1)`.
- **Zero noise.** The held-out curve has no U-shape: the top degree scores best held out, so validation selects it, and the animation reports this instead of forcing a U-shaped curve.
- **The chart's floor.** Errors are plotted on a log axis spanning two to four decades, sized from the spread of the run's scores, so a training error of exactly 0 has no finite log position. Those markers pin to the floor line with an `≈0` tag instead of being omitted.
- **A curve that leaves the plot.** The fitted curve exits the frame just past the edge at degrees 2 and 7, and by tens to hundreds of units at degrees 8 and 9. It is clipped at the frame boundary, and the interpolation beat's status line notes that the curve leaves the plot because the excursion reflects interpolation behavior rather than a rendering bug.

## Common Mistakes

**Reading "training loss is falling" as progress.** Training error decreases by construction as nested capacity grows. Watch it to confirm the optimizer is working, never to decide whether the model generalizes.

**Tuning against the test set.** Selecting models repeatedly from held-out scores turns that held-out set into part of the training loop. Standard practice uses three splits: train, validation (used for model selection), and a test set evaluated once at the end.

**Believing "simpler is safer."** Degree 1 has a held-out error of 0.1367, four times worse than degree 3. Underfitting carries a real error cost; the lowest validation error sits at the bottom of the U-shaped curve, not at its simplest end.

**Confusing capacity with parameter count in general.** Degree is the capacity control here because there is one input feature and a polynomial hypothesis class. In practice capacity depends on depth, width, tree count, or training time, and interacts with regularization: practitioners often keep a larger model and shrink its coefficients instead of switching to a smaller class.

**Assuming a bad held-out score means the model is too big.** It can instead mean the dataset is too small, which is the same capacity-to-data ratio viewed from the other side and is often cheaper to fix.

## A Note on Simplification

This lesson runs least-squares fitting (Householder QR in a Chebyshev basis, so the degree-9 interpolation is accurate to floating-point precision rather than exact symbolic arithmetic) and computes held-out scores live. It uses one input feature and a polynomial hypothesis class, whereas production models have many features and capacity controls other than polynomial degree. It also uses a single train/validation split rather than k-fold cross-validation and omits a final test set, stopping one step short of a three-way split. Finally, no regularization is applied, though regularization is often preferred over reducing model size in practice.
