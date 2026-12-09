---
title: "Backpropagation"
description: "Gradient descent and weight updates"
source: https://vizlearn.app/ai/neural-networks/backpropagation
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Backpropagation

Backpropagation computes the gradient of a neural network's loss with respect to
every weight in a single backward sweep. It applies the chain rule layer by
layer, reusing each layer's error signal to compute the one before it, so
getting all gradients costs roughly one extra forward pass instead of re-running
the network once per weight.

When a prediction misses its target, training needs to know how sensitive the
loss is to each weight. Perturbing weights one by one and re-running the network
for every parameter does not scale. Backpropagation reverses the pass: it starts
from the single scalar loss at the output, routes sensitivity backward through
the existing weights, and reuses those shared terms to compute every weight
gradient in one pass.

## Two Identities Power the Entire Backward Sweep

Each weight `w` affects the loss `L` through a chain of three steps: `w` shifts
a neuron's weighted sum (pre-activation) `z`, an activation function maps `z` to
`a`, and `a` feeds downstream into `L`. By the chain rule,
`∂L/∂w = ∂L/∂a · ∂a/∂z · ∂z/∂w`.

Efficiency comes from grouping the shared downstream factors into one number per
neuron: the error signal `δ = ∂L/∂z`, which measures how much the loss moves per
unit shift in that neuron's pre-activation `z`. Two rules then drive the whole
backward pass:

| Rule | Formula | Plain meaning |
| :--- | :--- | :--- |
| **Weight gradient** | `∂L/∂w = δ · input` | Multiply the target neuron's `δ` by the cached activation (or input) that wire carried forward. |
| **Propagate `δ` back** | `δ_prev = (Wᵀ·δ_next) ⊙ σ′(z)` | Route `δ_next` backward through the same forward weights `W` (transposed), then scale element-wise (`⊙`) by the neuron's local slope `σ′(z)`. |

For a layer of input weights, multiplying every hidden neuron's `δ_h` by every
input `x` forms the outer product `outer(δ_h, x)` (also written `δ_h ⊗ x`),
giving one gradient per connection.

In this lesson, every neuron uses the sigmoid activation `σ(z) = 1 / (1 + e⁻ᶻ)`.
Sigmoid squashes any real number strictly inside the open interval `(0, 1)`, so
a sigmoid output can approach `1` without ever reaching it. Its derivative
simplifies to `σ′(z) = s·(1 − s)` where `s = σ(z)`. Because the forward pass
already computed `s`, caching those activations lets the backward pass compute
`σ′` and every `δ · input` product with no extra forward passes.

Once every gradient is ready, the optimizer takes one downhill step,
`w ← w − η·∂L/∂w`, handing backpropagation's gradients to the update rule from
[Gradient Descent](https://vizlearn.app/ai/neural-networks/gradient-descent).

## Backpropagation Step by Step (2 → 2 → 1 Toy Net)

The default run executes one training step on a `2 → 2 → 1` sigmoid network with
squared-error loss `L = ½(ŷ − y)²`, small enough to verify every number on the
canvas by hand. Biases follow the same update rule (`∂L/∂b = δ`) in full
training and are held fixed here to keep attention on the six weights.

| Parameter | Default value | Role in the network |
| :--- | :--- | :--- |
| `x`, `y`, `η` | `x = [0.50, 0.90]`, `y = 1`, `η = 0.5` | Toy input pair, target, and learning rate |
| `W₁`, `b₁` | `W₁ = [0.15, 0.20; 0.25, 0.30]`, `b₁ = [0.35, 0.35]` | Input-to-hidden weights (row-major: `h₁`, then `h₂`) and fixed biases |
| `W₂`, `b₂` | `W₂ = [0.40, 0.45]`, `b₂ = 0.60` | Hidden-to-output weights and fixed bias |

1. **Forward · hidden.** Pre-activations `z = W₁·x + b₁ = [0.605, 0.745]` squash
   to `a = σ(z) = [0.647, 0.678]`, cached for the backward sweep.
2. **Forward · output.** `z_o = W₂·a + b₂ = 1.164`, giving
   `ŷ = σ(z_o) = 0.762`.
3. **Loss.** `ŷ − y = −0.238`, so `L = ½(−0.238)² ≈ 0.0283`. The factor of `½`
   cancels the exponent `2` on differentiation.
4. **Output error signal (`δ_o`).**
   `δ_o = (ŷ − y)·ŷ(1−ŷ) = (−0.238)·(0.181) = −0.043`. Because `δ_o` is
   negative, raising `z_o` lowers the loss.
5. **Output weight gradients.** `∂L/∂W₂ = δ_o · a = [−0.028, −0.029]`, reusing
   the same `δ_o` across both wires with the cached hidden activations `a`.
6. **Hidden error signals (`δ_h`).**
   `δ_h = (W₂·δ_o) ⊙ a(1−a) = [−0.0039, −0.0042]`. Multiplying by `W₂` (`0.40`
   vs `0.45`) routes slightly more blame to `h₂`, while both `W₂` and the
   sigmoid slopes `a(1−a) = [0.228, 0.218]` shrink the signal roughly tenfold.
7. **Input weight gradients.**
   `∂L/∂W₁ = outer(δ_h, x) = [−0.0020, −0.0035, −0.0021, −0.0038]`. Wires from
   the larger input `x₂ = 0.90` carry almost twice the gradient of wires from
   `x₁ = 0.50`.
8. **Update.** `w ← w − η·∂L/∂w` with `η = 0.5`. Every gradient is negative, so
   subtracting `η·∂L/∂w` increases all six weights (`W₂` moves to
   `[0.4140, 0.4646]`, `W₁` to `[0.1510, 0.2018, 0.2511, 0.3019]`).
9. **Verify.** Re-running the forward pass on the updated weights moves `ŷ` from
   `0.762` to `0.766` and lowers `L` from `0.0283` to `0.0275`.

On the canvas, amber sweeps left to right during the forward pass, red marks the
miss at the loss panel, orange sweeps right to left during the backward pass
with teal highlighting the cached activations being reused, and green runs the
verification pass. Switching to `x = [0.10, 0.80]` recomputes every activation,
error signal, and gradient.

The Inputs panel also varies `η ∈ {0.1, 0.5, 0.9}`. Changing `η` leaves all
gradients at the starting weights untouched while scaling the weight update and
single-step loss drop (`0.0002` at `η = 0.1`, `0.0008` at `η = 0.5`, `0.0015` at
`η = 0.9` on the default input).

## Why Running Backward Costs O(weights) Instead of O(weights²)

Measuring sensitivity in the forward direction asks, for one weight at a time,
how nudging that weight shifts the loss. Answering that for `W` weights takes
`O(W)` separate forward passes and `O(W²)` work overall. Running backward starts
from the single scalar loss, computes one `δ` per neuron, and turns each
incoming wire's gradient into a single multiplication.

That gap reflects the shape of training: millions of parameters feeding into
one scalar loss. Reverse-mode differentiation reuses shared downstream factors
(`δ`) instead of recomputing them. In a dense network, forward propagation costs
`O(weights)`, backpropagation costs `O(weights)`, and caching activations takes
`O(activations)` extra memory. The `784 → 25 → 25 → 10` network in
[Forward Propagation](https://vizlearn.app/ai/neural-networks/forward-propagation) trained all
20,475 of its weights with this same backward gradient pass over mini-batches,
paired with Adam as the update rule.

## Edge Cases: Saturation, Vanishing Gradients, and Step-Size Overshoot

- **Already exact.** If `ŷ = y`, then `δ_o = 0`, every weight gradient is zero,
  and no weight moves because squared error on that example is already zero.
- **Saturated sigmoids.** When a sigmoid activation nears `0` or `1`, its slope
  `σ′ = a(1−a)` approaches zero, choking the `δ` passed backward.
- **Vanishing gradients in deep stacks.** Because `a(1−a) ≤ 0.25`, every sigmoid
  layer multiplies `δ` by a small fraction (already a ~10× drop in one hop
  here). Deep sigmoid networks lose gradient magnitude at early layers, which is
  why deeper architectures favor ReLU and residual shortcuts.
- **Overshooting on a single step.** A gradient points downhill only locally at
  the current weights, and squared error over a sigmoid network is not convex.
  On this single-example `y = 1` sigmoid toy every positive `η` moves `ŷ`
  monotonically toward `1`, but on interior targets `y ∈ (0, 1)` or
  multi-example losses a sufficiently large `η` steps past the valley and raises
  the loss. Multi-step convergence and instability regimes are explored in
  [Gradient Descent](https://vizlearn.app/ai/neural-networks/gradient-descent).

## Common Mistakes in Backpropagation

- **Dropping the `σ′` factor.** A neuron's `δ` multiplies the incoming error by
  its local activation derivative. Leaving `σ′` out corrupts every nonzero
  upstream gradient.
- **Updating weights mid-backward.** Backward propagation must use the exact
  weights from the forward pass. Mutating `W₂` before computing `δ_h` evaluates
  the chain rule against a network that did not produce the loss.
- **Flipping a sign.** `δ_o = (ŷ − y)·σ′` and the update subtracts
  `η·∂L/∂w`. Reversing either sign turns descent into gradient ascent.
- **Discarding forward activations.** Every `∂L/∂w = δ · input` and sigmoid
  slope needs the forward activations. Dropping them forces recomputation during
  the backward sweep; activation checkpointing trades bounded recomputation for
  lower memory instead of reverting to one full pass per weight.
