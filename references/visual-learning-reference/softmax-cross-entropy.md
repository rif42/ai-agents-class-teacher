---
title: "Softmax & Cross-Entropy"
description: "Turn logits into probabilities, then score them against the correct class."
source: https://vizlearn.app/ai/neural-networks/softmax-cross-entropy
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Softmax & Cross-Entropy

Softmax turns a vector of raw scores into a probability distribution by exponentiating each score and dividing by their sum, so the ten outputs land in `[0, 1]` and sum to 1, up to floating-point rounding. Cross-entropy then scores that distribution against the correct label as `−log p_y`, and its gradient with respect to the scores collapses to `p − y`.

That gradient cancellation is why softmax and cross-entropy are commonly paired. Softmax acts as a soft `argmax`, turning leads in score space exponentially into leads in probability space, and cross-entropy grows without bound as the true class becomes less likely. When composed, the softmax factors cancel in the backward pass, leaving one subtraction `p − y`. Replacing cross-entropy with mean-squared error (MSE) removes that cancellation and shrinks the gradient when the classifier is confidently wrong. On the default digit in this lesson (a handwritten 3 classified as a 2 at 99.86% confidence), cross-entropy pushes back 361 times harder than MSE from identical probabilities.

## How Softmax and Cross-Entropy Work

The last layer of a classifier emits one raw score per class, called a logit. Logits are unbounded and signed: on the digit this lesson runs, eight of the ten are negative and the whole vector sums to `−29.52`, so they are not probabilities.

Softmax converts logits into a probability distribution in three steps: exponentiate every score (making all values positive and turning differences into ratios), sum the exponentials, and divide each entry by that sum. The result is non-negative and sums to 1 by construction.

Before exponentiating, implementations subtract the largest score from every score. Multiplying numerator and denominator by `e^(−c)` leaves the ratio unchanged, so `softmax(s) = softmax(s − c)` for any constant `c`. With `c = max(s)`, every exponent is at most 0 and `np.exp` cannot overflow. Without this shift, a logit of 800 (rare, but reachable in a poorly initialized network) produces `inf / inf = NaN` and breaks training.

Cross-entropy measures how much probability the distribution assigned to the true class. Its general form `−Σ yᵢ log pᵢ` sums over all ten classes, but for a one-hot target `y`, nine terms multiply by zero and the expression reduces to `−log p_y`. As `p_y` approaches zero, the loss climbs without upper bound.

Differentiating this loss with respect to the softmax input scores `s` (through the logarithm, the division, and the exponentials) cancels every softmax term:

`∂L/∂s = p − y`

The backward pass through the combined softmax and cross-entropy layer is the predicted distribution minus the one-hot target.

Here `s` is whatever vector enters softmax. With no temperature knob, `s` is just the raw logits `z`, giving the standard formula `∂L/∂z = p − y`. Dividing by a temperature `T` first (as this lesson lets you do) gives `∂L/∂z = (p(z / T) − y) / T` with respect to the raw logits — `T` both scales the gradient by `1/T` and alters `p` itself, changing magnitude and direction together.

## Softmax and Cross-Entropy Step by Step

The default run is a real MNIST test image of a handwritten **3** that the shipped 784→25→25→10 network classifies as a **2**. Every number below comes from that forward pass at temperature `T = 1.0`.

**1. The logits.** Ten raw scores: `z₂ = 10.00` is the largest, `z₃ = 3.42` is the runner-up, and the rest sit between `−1.79` and `−18.15`.

**2. The shift.** Subtract `10.00` from all ten. Class 2 becomes `0`, class 3 becomes `−6.578`, and the rest become more negative. The probabilities are unchanged, and the overflow risk is removed.

**3. Exponentiate.** `e⁰ = 1` for class 2, while `e^(−6.578) = 0.0014` for class 3: the 6.578-point lead becomes a factor of **719**. Eight of the ten exponentials fall below `1e-5`.

**4. Sum.** The ten exponentials add to `Σ = 1.0014`. Because one class already carries nearly all the mass, the normalizer stays close to 1, which signals a saturated softmax.

**5. Divide.** `p₂ = 0.9986`, `p₃ = 0.0014`, and the other eight classes sum to `1.57e-5`. The outputs are non-negative and sum to 1.

**6. Predict, and compare.** `argmax p = 2` at 99.86% confidence, while the label is 3: the network is confidently wrong.

**7. Both losses.** Cross-entropy reads one number: `−log(0.0014) = 6.5794` nats. MSE reads all ten: `½Σ(pᵢ − yᵢ)² = 0.9972` (half-sum squared error, labeled MSE here to match common notation — dividing by 10 would shrink its gradient by another 5×). Against a one-hot target this loss cannot exceed 1.0, so it reports 99.7% of its maximum. Both losses identify a poor prediction, whereas cross-entropy has no maximum and can score worse errors higher.

**8. One operator, two roads.** Both gradients reach the scores through the same Jacobian: `∂L/∂s = J · ∂L/∂p`, where `J = diag(p) − p pᵀ`. Cross-entropy differentiates to `−1/p₃ = −720.11` at the true class and zero at the other nine, so it selects one column of `J`. Every column of `J` carries its class probability as a factor; here `−1/p₃` is the exact reciprocal of `p₃`, giving `(−1/p₃) · p₃(1 − p₃) = p₃ − 1 = −0.9986` and canceling saturation. MSE enters the same matrix carrying `p₃ − 1 = −0.9986`, which has no `1/p` factor to cancel `p₃`. All ten columns contribute, yielding `p₃ · ((p₃ − 1) − pᵀ(p − y))` with the small factor `p₃` intact.

**9. Both gradients, on one axis.** Cross-entropy hands the optimizer `−0.9986` at the true class and `+0.9986` at the wrong class (pushing class 3 up and class 2 down equally). MSE hands back `−0.0028` from the same probabilities and label, a gradient **361× weaker** on an example that needs strong correction.

Evaluating step 8's bracket for MSE gives `0.0014 × (−1.9944) = −0.0028`. Both losses pass through the same Jacobian: cross-entropy retains `p − y` because `−1/p₃` cancels the Jacobian's `p₃` factor, whereas MSE keeps the `p₃` attenuation.

## Why Cross-Entropy and Not MSE

MSE is poorly matched to softmax classification because its gradient vanishes in the exact regime where correction matters most: confident errors.

Compare what MSE reports on this digit against a digit the network classifies right at `p = 1.0`. The **losses** separate cleanly (`0.9972` against `0.0000`), while the **gradients** do not (`0.0028` against `9.6e-22`). On the scale of cross-entropy's gradient, both look nearly flat: MSE records that the prediction is wrong, yet a confidently wrong prediction produces only a small nonzero update despite needing substantial correction.

Raising the temperature confirms that saturation drives the gap. Setting `T = 3.0` divides the logits before softmax without retraining, raising `p₃` from `0.0014` to `0.0935` and reducing the gradient ratio from 361× to **6.4×**. On a digit where the network is maximally confident and right, raising the temperature instead opens a gap where none existed. The ratio tracks saturation rather than shrinking monotonically with temperature.

There is also a computational cost argument that is often overstated. Computing `J(p − y)` by materializing `J` explicitly builds a dense `C × C` matrix because the outer product `p pᵀ` fills every entry, costing `O(C²)` in time and memory. At ten classes that cost is small; for a 50,000-token vocabulary, the matrix has 2.5 billion entries (about 20 GB in float64 per example).

That matrix is avoidable, however. Expanding `J(p − y)` gives `p ⊙ ((p − y) − pᵀ(p − y))`, which runs in `O(C)` without forming `J` (the identity this lesson uses for the MSE gradient). The quadratic cost belongs to the naive implementation, whereas the vanishing gradient belongs to composing MSE with softmax.

## Edge Cases

- **`p_y` underflows to zero.** In that case `−log(0)` evaluates to `+inf` and breaks training. Logit-based losses avoid computing softmax and then taking its log; they fuse both steps via log-sum-exp (PyTorch's `cross_entropy`, TensorFlow's `softmax_cross_entropy_with_logits`) to stay finite.
- **Deleting the max-shift.** Because the shift is algebraically exact, the probabilities do not change. On this example it would not overflow either (the largest score is `10.00` and `e^10 ≈ 22026`); the guard matters near `e^710`, where float64 runs out of exponent.
- **A correct, maximally confident prediction.** At `T = 1`, the confident 6 has `p_y ≈ 1 − 2.5e-11` (printed as `1.0000`), and cross-entropy's loss and gradient are both about `2.5e-11`; almost no update is needed for an example the model already gets right. When both gradients fall below `1e-4` (the canvas's four-decimal display precision), the lesson suppresses the CE/MSE ratio because a quotient of two negligible gradients is uninformative.
- **Non-one-hot targets.** Label smoothing and distillation replace `y` with a soft target. `∂L/∂s = p − y` still holds for any normalized target distribution, while the `−log p_y` shortcut does not because more than one term survives.

## Common Mistakes

- **Applying softmax twice.** PyTorch's `cross_entropy` and other interfaces configured for logits take raw scores and apply softmax internally; other APIs expect probabilities. Feeding probabilities into a logit interface runs softmax on a softmax, flattening the distribution and weakening every gradient while training continues poorly.
- **Reading cross-entropy in bits.** `np.log` computes the natural log, so the loss is in nats. A loss of `2.3` is `ln 10`, matching uniform guessing among ten classes. Divide by `ln 2` to convert to bits.
- **Treating the logit gap as the probability ratio.** A 6.578-point lead is not a 6.6× ratio. Exponentiation turns differences into ratios, making 6.578 points a 719× factor, which is why small changes in the last layer's weights can flip a confident prediction.
- **Auto-scaling the probability axis when you plot it.** A saturated distribution and a flat one look similar if the y-axis fits itself to the data. Pin the axis to `[0, 1]` so the distribution's shape stays visible.
- **Concluding that MSE is broken.** MSE is a common loss for linear-output regression, but pairing it with softmax introduces a Jacobian that shrinks gradients in a saturated regime; how often a classifier visits that regime depends on training.

This animation simplifies three aspects: it scores one example rather than a mini-batch, stops the gradient at the logits instead of continuing into the weights (covered in [backpropagation](https://vizlearn.app/ai/neural-networks/backpropagation)), and rescales fixed logits with temperature rather than retraining the network. The arithmetic, probabilities, and both gradient vectors are computed live from a trained model on a real test image.
