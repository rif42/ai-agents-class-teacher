---
title: "Support Vector Machine"
description: "The boundary with the widest margin between classes, set by its support vectors."
source: https://vizlearn.app/ai/classical-ml/svm
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Support Vector Machine

A support vector machine is a linear classifier that chooses its decision boundary by maximizing the margin (the width of the empty corridor it can fit between the two classes). In the hard-margin case, points with nonzero dual coefficients are support vectors and lie on the corridor walls. Every other point could be deleted and nothing would move.

Soft-margin support vectors may also lie inside the corridor or on the wrong side.

A perceptron stops at the first line that classifies the training set without error, and on separable data there are infinitely many such lines, most of which sit close to the points and generalize poorly. Vapnik framed the problem as fitting the widest empty street between the two classes and placing the decision boundary along its center line.

## How a Support Vector Machine Works

Zero training error does not choose a unique boundary. On the twelve points in this lesson, lines at 30°, 45°, and 60° all separate the A cluster from the B cluster without a mistake. Error count cannot rank them; margin width can.

Fix an orientation, and the widest empty band around it is determined by pushing the two parallel walls apart until each hits a point. That width scores the orientation, and the SVM selects the orientation with the largest width. The optimization searches all orientations simultaneously.

In coordinates, scale the weights so the corridor's two walls are `w·x + b = +1` and `w·x + b = −1`. The perpendicular distance between those walls is `2 / ‖w‖`, so **maximizing the margin is minimizing `‖w‖`** subject to every point staying on its own side: `yᵢ(w·xᵢ + b) ≥ 1`. That is a convex quadratic program, and its dual attaches one number `αᵢ ≥ 0` to each training point under two conditions:

`w = Σ αᵢ yᵢ xᵢ` and `Σ αᵢ yᵢ = 0`.

The weight vector is a weighted sum *of the data itself*. The optimality conditions force `αᵢ = 0` for every point not touching a wall: a point strictly outside the corridor has slack, so its constraint is non-binding and contributes nothing. Only nonzero-alpha wall points contribute; redundant wall points can also have alpha zero. Here three points out of twelve have nonzero alpha.

## Support Vector Machine Step by Step

The default run uses twelve labeled points (six A in the upper left, six B in the lower right) and configured `C = 0.1`. For separable data, the opening comparison chapter first solves the hard-margin problem (using a large penalty `C = 1000`); the final chapter then uses the configured soft-margin C.

**Five separators.** The animation opens by drawing five different lines through the gap. Every one makes zero training errors, showing that zero error leaves the choice of line underdetermined.

**Two orientations, measured.** Take the 30° line and widen its band until it touches a point: it fits **1.27**. Take the 60.3° line: **2.11**. The ledger on the left records both as numbers and bars for direct comparison.

**The maximum.** Sweep to 45° and the band opens to **2.83**, wider than either candidate and wider than any other angle. Concretely, `w = (−0.50, 0.50)` and `b = 0.00`, which puts the boundary on the line `y = x` and gives `2 / ‖w‖ = 2 / 0.707 = 2.83`. The panel on the right plots the corridor's width at every angle that separates this data, from 18.5° to 80.5°, forming one curve with its apex at 45°. Both measured orientations sit on that curve below the peak.

**Three support vectors.** Rings appear on `A(−4, −2)`, `A(1, 3)` and `B(2, 0)`, the only points touching a wall. Each reads `y(w·x + b) = 1.00`, while the nearest point not touching a wall reads 1.50. A constraint held with equality is one the optimum presses against, and `αᵢ · (yᵢ(w·xᵢ + b) − 1) = 0` allows `αᵢ` to be nonzero. Every other point has slack, pinning its `α` to 0. The three alphas are `0.05`, `0.20` and `0.25`, and both dual conditions can be checked directly from the screen. The equality constraint gives `0.05 + 0.20 − 0.25 = 0`, and the weight vector gives:

`0.05·(−4, −2) + 0.20·(1, 3) − 0.25·(2, 0) = (−0.50, 0.50)`

which matches the `w` the solver reported. The remaining nine points have `α = 0` and drop out of the sum.

**The experiment, run twice.** The animation applies the same test to two different points. First it takes `B(5, 0)`, a point with `α = 0`, slides it **6.58 units** across the plane to `(0.35, −4.65)` (two-thirds of the plot's width), and re-solves the quadratic program from scratch. The result keeps the same `w`, `b`, three support vectors, and 2.83 width to the last decimal. Next it takes `B(2, 0)`, the support vector with the largest alpha, and backs it **2.00 units** off the wall it was touching. Re-solving opens the corridor to **3.54** and changes the support set: `B(0, −3)` takes over the role the moved point held. Moving a non-support point 6.58 units changed nothing; shifting a support vector 2.00 units changed both the margin and the active support set.

**The price of a violation.** Both points return to their original positions, and `C` drops to `0.1`. The corridor widens to **3.61** and tilts slightly to 47.15°, while two points, `A(1, 3)` and `B(2, 0)`, end up *inside* it, still on the correct side but no longer respecting the margin. The model trades two margin violations for a wider corridor.

## Why the Widest Corridor Wins

The corridor is an error budget. A boundary pressed against the data flips its answer on a small perturbation of one point; a boundary with a 2.83-unit corridor (about 1.415 units on each side) tolerates much larger shifts before reversing a prediction. This motivates margin-based generalization bounds. Max margin serves as a *prior* rather than a theorem about a specific dataset: it bets that test points resemble the training distribution, and that bet can fail.

The dual form also compresses the trained model. Because `w = Σ αᵢ yᵢ xᵢ` sums over support vectors only, the stored model is a subset of training points and their alphas. Training solves a quadratic program, which scales between quadratic and cubic in the number of samples for dense kernel or generic QP approaches; specialized linear SVM solvers scale much further. Prediction costs one dot product with `w`, or, with a kernel, one kernel evaluation per support vector.

That cost profile guides both when to use an SVM and how to tune it. It works well on datasets of thousands to tens of thousands of rows with many features on a comparable scale (such as text classification and small tabular problems) and is a poor fit for million-row logs. Standardize the features first, then cross-validate `C` on a logarithmic grid rather than a linear one. The slider in this lesson runs from 0.03 to 100 in log steps for that reason: the relevant regimes span orders of magnitude, whereas a linear sweep concentrates samples in the flat high-`C` region. With a kernel, watch the support-vector count during tuning. It determines model size and prediction cost, and a fit that retains most of the training set merits checking prediction cost and validation quality, though it is not automatically wrong.

## Soft Margin: What C Buys

Hard margin fails whenever no empty corridor exists. Real data overlaps, and one mislabeled sample makes the hard constraints unsatisfiable. Soft margin adds a slack term and minimizes `½‖w‖² + C · Σ max(0, 1 − yᵢ(w·xᵢ + b))`. Every point inside the corridor or on the wrong side pays a hinge penalty, and `C` sets the exchange rate between a narrower corridor and an additional violation.

Large `C` makes violations expensive, so the fit obeys its worst point. Small `C` makes them cheap, so the fit widens the corridor by accepting violations. On separable data, `C` has no effect until it drops low enough to make a violation worthwhile: every `C` at or above 0.25 here returns the same 2.83 corridor, and the `Strict (C = 100)` recipe demonstrates that plateau.

The `One point in the gap` recipe tests the opposite regime. It adds a single B point at `(−1, 0)`, inside the gap on A's side. The data remains separable, so hard margin still finds a solution, but it shrinks to a **0.71-wide** corridor (a quarter of what the clusters supported before), with the intruder as one of its three support vectors. One sample controls a third of the model. Dropping `C` to 0.3 restores the full 2.83 corridor at the cost of one misclassified training point. Trading one training mistake for four times the margin clearance is why soft margin exists and why `C` is the primary hyperparameter to tune.

## Edge Cases

- **A point on a wall.** A point with `yᵢ(w·xᵢ + b) = 1` may have nonzero alpha, but equality alone does not guarantee it: a redundant wall point can still have alpha zero. Being a support vector depends on the configuration of the solution rather than a fixed property of the sample.
- **Non-separable data.** Hard margin has no feasible solution when classes overlap. Soft margin always has one, which motivates soft-margin formulations in practice. Drag a B point deep into the A cluster on the plane editor and the lesson drops the empty-corridor chapter instead of pretending a gap exists.
- **Every support vector pinned at `α = C`.** When no support vector sits strictly between 0 and `C`, the bias `b` is determined only up to an interval: the corridor's width is unique, while its exact offset is not. The shipped recipes avoid this regime.
- **Unscaled features.** The margin is measured in the input units. A feature in dollars and a feature in kilometres do not compete on equal footing, so maximizing the width becomes maximizing width along the large-magnitude axis. Scale features whose units differ before fitting; standardization is the usual choice, though not the only one.
- **Duplicate points.** Two identical training points give the dual a pair with no curvature to separate them. The config panel refuses a drop onto an occupied cell for that reason.

## Common Mistakes

- **Thinking more data makes a better boundary.** Adding a thousand points deep inside the A cluster changes nothing, because all of them receive `α = 0`. What improves an SVM is data *near the boundary*, which is why SVMs pair well with active learning.
- **Reading `C` as a learning rate.** `C` is a penalty weight on margin violations rather than a step size or an iteration count. The convex optimum it defines is exact, though a larger `C` can make the solver take longer to reach it.
- **Charging every violation the same price.** `C` multiplies the hinge loss, not a count of violations. A point that slips slightly inside the corridor pays a fraction of `C`; one sitting deep inside, or on the wrong side, pays several times as much. Dropping `C` therefore buys room with shallow violations first; on the default run, `C = 0.1` pulls two points just inside the walls and misclassifies none.
- **Assuming the corridor is always empty.** With small `C` it is not: the two walls remain `w·x + b = ±1`, while points may sit inside and pay the hinge penalty. The width `2/‖w‖` stays meaningful, whereas "no point closer than this" no longer holds.
- **Treating the support vectors as the important data.** They are the *binding constraints*, which differs from the most informative or most typical samples. Remove one and another point may take over (as `B(0, −3)` does in the animation), or the remaining support vectors carry the boundary alone.
- **Expecting max margin to be optimal.** Max margin is a useful default rather than a guarantee of best generalization. On noisy, overlapping data, validate `C` instead of assuming a widest empty corridor is feasible or best.

## A Note on Simplification

This lesson shows a linear soft-margin SVM on twelve or thirteen points in two dimensions so the arithmetic can be verified by hand. Production use adds pieces omitted here: kernels (replacing `⟨xᵢ, xⱼ⟩` in the dual with a kernel function for curved boundaries without changing the dual theory), feature scaling, multi-class schemes such as one-vs-rest, and cross-validated `C` selection instead of a manual slider. The dual is solved live by SMO, with the solver iterations kept backstage so the animation focuses on the geometry of the solution. Treat this as a visual explainer rather than a substitute for a course in convex optimization.
