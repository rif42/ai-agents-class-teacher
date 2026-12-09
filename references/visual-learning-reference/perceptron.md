---
title: "Perceptron"
description: "Single-layer neural network basics"
source: https://vizlearn.app/ai/neural-networks/perceptron
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Perceptron

The perceptron is the simplest learning algorithm in machine learning: a single artificial neuron that classifies points with a straight line and corrects that line every time it misclassifies one. On linearly separable data it provably converges after a bounded number of updates; on data like XOR it provably never converges.

Think of the decision boundary as a rope dividing two groups of points: whenever a point falls on the wrong side, it pulls the rope toward itself. The displayed rule uses only the signed margin and an additive correction (it can also be derived from a perceptron loss, though this lesson does not take that route). The 1962 convergence proof and Minsky and Papert's 1969 analysis of single-layer limits show when this additive update is enough and when a single line cannot separate the data.

## How the Perceptron Works

A point `x = (x₁, x₂)` receives the linear score `w·x + b`, and the perceptron classifies by its sign: positive predicts `+1`, negative predicts `-1`. The weight vector `w` is the boundary's normal vector, pointing toward the positive side, while `b` offsets the boundary from the origin. Changing the direction of `w` rotates the line (scaling `(w, b)` together by a positive constant leaves the boundary unchanged); changing `b` translates it.

Training cycles through the points in a fixed order. At each step, a point with true label `y` counts as a *mistake* whenever `y · score ≤ 0`. Because the inequality is non-strict (`≤`), a point sitting directly on the boundary counts as misclassified regardless of its label. That tie rule bootstraps learning from the all-zero start `w = (0, 0)`, `b = 0`: every initial score is `0`, so the first check always triggers an update.

Each correction applies a single additive update: `w ← w + y·x` and `b ← b + y`. A misclassified positive point adds its coordinates to `w`, pulling the normal vector toward it; a misclassified negative point subtracts its coordinates, pushing the normal away. On the canvas, the update vector `y·x` attaches tip-to-tail to `w` as the boundary rotates to its new position. Correctly classified points leave `(w, b)` unchanged.

The learning rate is fixed at `η = 1`. Starting from `w = (0, 0)` and `b = 0`, every reachable parameter state is a sum of the mistakes encountered so far. Replacing `η = 1` with any other fixed positive learning rate scales `(w, b)` by that same positive constant, which never flips the sign of any score. Because a different positive `η` changes only the printed magnitudes and not a single prediction, the config panel omits a learning-rate control.

The run ends when a full pass over the dataset makes zero mistakes. At that point the line separates the two classes, and every subsequent pass leaves the parameters unchanged.

## Perceptron Step by Step

The default **Separable** dataset has 8 points: four labeled `+1` (indigo) in an upper arc, four labeled `-1` (magenta) below, visited in index order, starting from `w = (0, 0)`, `b = 0`.

**Pass 1 (3 mistakes).** Point 0 at `(4, 2)` with label `+1` scores `0`; the tie rule counts it as a mistake and updates to `w = (4, 2)`, `b = 1`, creating the boundary. Point 1 at `(-2, -3)` with label `-1` scores `-13` and is correct. Point 2 at `(-4, 2)` with label `+1` scores `-11` (wrong side), updating to `w = (0, 4)`, `b = 2` and turning the boundary horizontal. Point 3 at `(3, 0)` with label `-1` scores `2` (wrong side), updating to `w = (-3, 4)`, `b = 1`. Points 4 through 7 are all classified correctly (scores `11, -17, 19, -12`).

**Pass 2 (2 mistakes).** Both mistakes occur on points updated in pass 1. Point 0 now scores `-3` because the pass-1 updates for points 2 and 3 shifted the line across it, triggering an update to `w = (1, 6)`, `b = 2`. Point 3 then scores `5`, forcing a second update to `w = (-2, 6)`, `b = 1`. The remaining six points pass without error.

**Pass 3 (0 mistakes).** All eight scores have the right sign, the pass ledger records zero mistakes, and the run converges at `w = (-2, 6)`, `b = 1` after 5 updates in total. Points 0 and 3 each triggered two updates (and point 2 triggered one); points lying close to the separating boundary account for the repeated corrections.

## When the Perceptron Converges — and Why XOR Breaks It

The perceptron convergence theorem bounds how many mistakes the rule can make on linearly separable data. For the bias-updating rule here, augment each input as `(x, 1)` and the parameters as `(w, b)`. If a unit separator gives every augmented example signed margin at least `γ > 0` and every augmented input has norm at most `R`, the algorithm performs at most `(R/γ)²` updates. These augmented-space quantities are not identical to the displayed 2-D boundary distance and radius. Notice that the bound does not include the sample count `n`: the update cap depends on the margin between classes rather than dataset size. The **Narrow margin** preset illustrates this directly: using the same 8-point size, bounding box, and update rule, its narrower gap produces passes of `8, 5, 0` mistakes (13 updates) compared with `3, 2, 0` (5 updates) on the default preset.

When no separating line exists, the update rule never reaches a zero-mistake pass. In the **XOR** preset, four points sit at the corners of a square with diagonally opposite pairs sharing each label, a layout no straight line can separate. In this fixture, pass 2 ends in the exact parameter state that ended pass 1. Because the visit position and update rule are deterministic, every subsequent pass repeats the same sequence, proving this run cycles. Nonseparability alone does not establish bounded weights or a cycle for every dataset, but the repeated pass-end state proves it for this trajectory.

This is the representational limit Minsky and Papert analyzed in 1969: a single linear threshold unit cannot separate the XOR pattern. Multi-layer networks trained with [backpropagation](https://vizlearn.app/ai/neural-networks/backpropagation) overcome this limit; a single nonlinear hidden layer can partition the plane into regions no single line can form.

*A note on the visualization:* the "cycles forever" status comes from pass-end state tracking built into the visualizer, which flags the first repeated state. A basic perceptron trainer omits that detector and instead stops after a fixed pass budget.

## Edge Cases

- **`score = 0`.** Because the update condition uses `≤`, a zero score counts as a mistake for either label; there is no neutral zone on the boundary.
- **`w = (0, 0)`.** No separating line exists because every point scores `b` (which is `0` here). This occurs at initialization and briefly mid-run in the XOR preset, where the canvas removes the boundary.
- **The same point can force updates in several passes.** Points 0 and 3 each trigger two updates in the default run because fixing later points can move the boundary back across earlier ones.
- **Visit order changes the trajectory.** The separable-data update bound does not require this fixed order, provided violated examples continue to be processed. A zero-error pass is impossible for XOR, but the particular repeated-state cycle shown here depends on the deterministic visit order.

## Common Mistakes

- **Believing convergence means a *good* line.** The theorem guarantees *a* separator, not the widest one. The default run's final line is tilted and leaves a narrower margin than the widest possible separator (and the Narrow margin preset finishes closer to the negative class). Maximizing the margin requires a different algorithm, such as an SVM.
- **Blaming the learning rate for XOR.** No η converges there; the failure is the data's geometry, not the step size. From `w = (0, 0)` and `b = 0`, positive `η` does not change predictions.
- **Over-generalizing the bound.** `(R/γ)²` counts *updates*, not passes, and only exists when the data is separable.
- **Forgetting the tie rule.** Implementing the mistake test as `sign(score) ≠ y` instead of `y·score ≤ 0` leaves the all-zero start scoring every point as a tie and, depending on your sign convention, never firing the first update.
