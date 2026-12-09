---
title: "Loss Function"
description: "How wrong a prediction is — the surface gradient descent walks downhill."
source: https://vizlearn.app/ai/neural-networks/loss-function
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Loss Function

A loss function scores how far a model's prediction is from the target, and gradient-based optimization uses its derivative to compute parameter updates. Two loss functions can agree on *which* predictions are wrong while producing sharply different update magnitudes.

Mean squared error paired with a sigmoid output produces a gradient 25 times smaller than cross-entropy at `p = 0.02`, right when the model is confidently wrong.

Think of two teachers grading the same wrong answer: one marks how far off the answer was, while the other only notes that it was wrong without giving a strong signal to adjust. This lesson compares both behaviors side by side using one sigmoid unit, one training example, one learning rate, and two loss curves.

## How a Loss Function Works

A single sigmoid unit computes a raw score called the **logit**, written `z`, and converts it into a probability with `p = σ(z) = 1 / (1 + e⁻ᶻ)`. Training updates `z` in the direction that reduces the loss: `z ← z − η·∂L/∂z`, where `η` is the learning rate.

The difference between the two losses comes from that derivative. Squared error scores the prediction as `L = (p − y)²`, and the chain rule gives

`∂L/∂z = 2(p − y) · p(1 − p)`

because the sigmoid contributes its own slope `dp/dz = p(1 − p)`. Cross-entropy scores it as `L = −[y log p + (1 − y) log(1 − p)]`, and the same chain rule gives

`∂L/∂z = p − y`

The `p(1 − p)` factor cancels out. Cross-entropy is the *matched* loss for a sigmoid output because its derivative against `p` cancels the sigmoid's slope `dp/dz`.

Dividing the cross-entropy gradient by the squared-error gradient gives the ratio between the two learning signals:

`1 / (2p(1 − p))`

This ratio depends only on `p`. At `p = 0.5` it reaches its minimum of 2. At `p = 0.02` it is 25.5, and at `p = 0.001` it reaches 500. Squared error's gradient collapses where the sigmoid is flattest, which is where the model is most confident in a wrong prediction and needs the largest correction.

The value 25.5 assumes squared error is written as `L = (p − y)²`. Under the alternative form `L = ½(p − y)²`, the ratio doubles to 51; multiplying the loss by any constant `c` yields `1 / (2c·p(1 − p))`. Rescaling changes the constant factor, but it cannot remove the `p(1 − p)` term, which varies with the prediction itself.

On the canvas, both curves share one pair of axes with the logit `z` running left to right. Plotting against `z` rather than `p` is required because saturation comes from `dp/dz`; plotting loss against `p` would hide the flat region. Against `z`, MSE forms a **plateau** on the left with little slope to descend, whereas cross-entropy forms a steep **ramp** falling from the top-left corner. Two markers (a hollow ring for MSE and a filled disc for cross-entropy) start stacked at the same prediction and separate as updates run.

The two curves share a vertical axis even though they use different units: MSE is in probability-squared and cross-entropy is in nats. Their vertical heights are not directly comparable. The comparable quantity is the step size along `z`, because both runs multiply their gradient by the same `η` and apply it to the same `z`.

## Loss Functions Step by Step

The default run starts at `p₀ = 0.02` with target `y = 1` (the unit is 98% confident the answer is "no" when the target is "yes"), with `η = 1.00` and a budget of 8 steps for both losses. At `η = 1`, the update is `z ← z − ∂L/∂z`, so the number on each gradient bar equals the change in the marker's logit (the bar and the logit axis use different visual scales).

**Start.** `p = 0.02` corresponds to `z = −3.892`. Both markers sit at that same x, one on each curve.

**Score.** MSE evaluates `(0.02 − 1)² = 0.9604`, while cross-entropy evaluates `−log 0.02 = 3.9120`. Because the units differ, those two raw loss values are not directly comparable.

**Step 1.** MSE's slope is `2(0.02 − 1)(0.02)(0.98) = −0.0384`, while cross-entropy's is `0.02 − 1 = −0.9800`. The ratio is 25.5, visible directly in the tangents: over the same horizontal span, MSE's tangent drops about 6 pixels while cross-entropy's drops about 145. Applying those updates moves MSE to `p = 0.0208` and cross-entropy to `p = 0.0516`.

**Step 2.** MSE's gradient grows by less than 4% to `−0.0398`. Cross-entropy's gradient is `−0.9484`, still close to its maximum, because `(p − y)` shrinks only as the prediction improves. MSE reaches `p = 0.0216`; cross-entropy reaches `p = 0.1231`.

**Steps 3 and 4.** Cross-entropy climbs to `p = 0.2523`, then `0.4161`, approaching the decision boundary. MSE moves to `0.0225`, then `0.0234`, leaving a tight cluster of dots within 55 pixels.

**Step 5.** Cross-entropy's logit crosses zero (`z = 0.245`), bringing `p` to `0.5610` on the correct side of the decision boundary. MSE is at `p = 0.0245`.

**Steps 6 through 8.** Cross-entropy advances to `0.6647`, `0.7349`, and `0.7832`, with smaller steps as `(p − y)` decays near the target. MSE finishes at `p = 0.0282`.

Across all 8 steps, cross-entropy moved the prediction by 0.7632 while MSE moved it by 0.0082, ninety-three times less progress under the same model, example, and learning rate. Cross-entropy's loss fell 94%, whereas MSE's fell 1.7%. At `η = 1.00`, MSE needs **33 steps** just to reach `p = 0.5`.

## Why the Gradient Vanishes Where It Matters Most

The factor `p(1 − p)` peaks at `0.25` when `p = 0.5`, drops to `0.0196` at `p = 0.02`, and approaches zero near both endpoints. Multiplying MSE's error term `2(p − y)` by `p(1 − p)` produces a gradient that is largest near the middle and vanishes at both tails, including the tail where the model is confidently wrong.

This failure mode is **saturation**. When the unit sits in the flat tail of the sigmoid, squared error scales the update by that small slope, so the model corrects its most confident errors most slowly. Squared error still assigns a large loss value to the wrong answer, but its gradient tracks the flatness of the sigmoid rather than the size of the prediction error.

Cross-entropy cancels that factor by construction. Its `−log p` term grows steep as `p → 0` at the exact rate needed so that after applying the chain rule, the surviving gradient is `(p − y)`, proportional only to the prediction error.

Two boundaries keep this result in scope.

First, vanishing gradients come from **MSE composed with a saturating output**, not from squared error on its own. Replacing the sigmoid with a linear output gives `∂L/∂z = 2(p − y)` with no vanishing factor, which is why MSE remains standard for regression.

Second, a larger learning rate can push MSE out of the flat region, and you can test that in the player: at `η = 5.00`, MSE crosses `p = 0.5` on the eighth and final step. However, `η` is a global scalar shared across parameters, while `p(1 − p)` varies by unit and by training example. Raising `η` cannot compensate cleanly for a per-example factor, whereas using the matched loss removes that factor directly.

In practice, this leads to three choices. For sigmoid or softmax outputs, pair the output with cross-entropy so the gradient survives saturation. For regression with a linear output, squared error has no saturation penalty and remains appropriate. In multi-layer networks, the chain rule propagates the logit gradient backward to weights as `∂L/∂w = (∂L/∂z)·x`, so shrinking `∂L/∂z` scales down every weight update and upstream layer behind it.

## Edge Cases

- **Starting unsure (`p₀ = 0.50`).** The gradient ratio is at its minimum of 2.0, and both losses learn, reaching final predictions of 0.775 and 0.886. The stall occurs only under saturation.
- **Starting already right for `y = 1` (`p₀ = 0.98`).** The ratio is 25.5 again, but *both* gradients are small (0.0008 and 0.0200) and both runs stay near the correct answer. A small gradient is only a problem when the prediction is wrong.
- **The target `y = 0`.** The animation uses `y = 1`, but the same symmetry holds for `y = 0`: both gradients keep their form, so a unit at `p = 0.98` when the target is "no" stalls in the opposite tail for the same reason.
- **A learning rate too small (`η = 0.25`).** Neither run reaches `p = 0.5` inside 8 steps. The run reports that outcome rather than claiming convergence.
- **`p` never reaches 0 or 1.** `log(0)` is undefined, and target `y = 0` would need `log(1 − p)` at `p = 1`. For finite logits the mathematical sigmoid never attains its limits, though floating-point arithmetic can round to an endpoint; the generator clamps the probability before taking a logarithm so cross-entropy stays finite for every input setting.
- **The markers can coincide.** When both losses sit near zero, the hollow ring and the filled disc share the same coordinates, so the ring renders centered around the disc at their true positions.

## Common Mistakes

- **Comparing the two curve heights.** MSE lives in probability-squared, cross-entropy in nats. Treating cross-entropy's larger loss value as a harsher penalty is a unit error; compare the *steps*, which share `η` and the same `z`.
- **Believing the loss value drives training.** Each update uses only the gradient `∂L/∂z`, never the scalar loss value `L` itself. Removing the scalar loss calculation leaves every parameter step unchanged: the loss value reports progress while the slope determines how fast the parameter moves.
- **Reading "small gradient" as "broken".** Near the target, a small gradient is expected because only small corrections remain. Saturation is a problem when the gradient is small far from the target.
- **Blaming squared error.** Squared error is fine on its own. Squared error *on a saturating output* causes the stall, and the fix is either a matched loss (cross-entropy for sigmoid, softmax cross-entropy for multi-class) or an output that does not saturate.
- **Computing cross-entropy from the probability in production.** This lesson computes the sigmoid first and then clamps `log(p)` so `p` stays visible on screen. Production libraries such as PyTorch (`BCEWithLogitsLoss`) and Keras (`from_logits=True`) take the logit `z` directly and fuse both steps into one numerically stable expression, avoiding clamping and reducing NaN risk.
- **Reaching for a bigger learning rate first.** A larger learning rate can paper over the stall, as the `η = 5.00` example shows, but it also amplifies every other gradient in the network by the same factor and cannot adapt per example to `p(1 − p)`.

## A Note on Simplification

Everything animated here uses real arithmetic (a real sigmoid, analytic gradients, and a fixed 8-step budget) on a minimal single-unit setup. Production training averages loss over mini-batches and multiple output units, and updates weights in `z = w·x + b` rather than stepping `z` directly; stepping `z` here keeps the loss geometry visible without extra parameters. There is no regularization, momentum, or Adam. Finally, the two curves show two separate models compared side by side rather than one model optimizing both losses, though real training can combine multiple objectives.
