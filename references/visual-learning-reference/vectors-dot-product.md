---
title: "Vectors & Dot Product"
description: "Vectors, weights, and the dot product — the weighted sum every model is built on."
source: https://vizlearn.app/ai/classical-ml/vectors-dot-product
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Vectors & Dot Product

The dot product of two vectors multiplies matching coordinates and adds the results: `w·x = w₁x₁ + w₂x₂`. That same number equals `|w|·|x|·cos θ`, so its **sign** comes from the angle alone (positive within 90°, zero at 90°, negative beyond) while its **size** scales with the vector lengths. Every linear classifier, neural layer, attention score, and vector search query starts with this one multiply-and-add score.

Think of `w` as a set of feature weights and `x` as an input. Multiplying `w₁·x₁ + w₂·x₂` never asks for an angle or a ruler, yet the resulting score tells you which side of the 90° line `w·x = 0` the input falls on, and how strongly it aligns along `w`.

## Why Coordinates Match Angle and Shadow

In 2-D, the coordinate formula takes two multiplications and one addition; in `d` dimensions it sums `wᵢ·xᵢ` across all `d` matching slots. Why does pure coordinate arithmetic know anything about the angle `θ` between two arrows?

Place `w` and `x` tail-to-tail at the origin so their tips form a triangle whose third side is `w − x`:

1. **Law of Cosines (geometry):** `|w − x|² = |w|² + |x|² − 2·|w|·|x|·cos θ`.
2. **Coordinate expansion (algebra):** `(w₁ − x₁)² + (w₂ − x₂)² = (w₁² + w₂²) + (x₁² + x₂²) − 2·(w₁x₁ + w₂x₂) = |w|² + |x|² − 2·(w·x)`.
3. **Cancel `|w|² + |x|²` and divide by `−2`:** `w·x = |w|·|x|·cos θ`.

Three geometric facts follow immediately for any nonzero vectors `w` and `x`:

- **Length via self-dot:** `v·v = v₁² + v₂² = |v|²`, so `|v| = √(v·v)` (Pythagoras in any dimension).
- **Direction via cosine:** dividing out both lengths leaves `cos θ = (w·x) / (|w|·|x|) ∈ [−1, +1]`.
- **Signed shadow (projection):** dropping a perpendicular from `x`'s tip onto `w`'s line casts a signed shadow `|x|·cos θ` (positive along `w`, zero at 90°, negative behind `w`). Multiplying that shadow by `|w|` gives `w·x = |w| × shadow`.

Because `|w| > 0` and `|x| > 0`, the sign of `w·x` matches the sign of `cos θ` alone:

- `θ < 90°` → `w·x > 0` (`x` lies on the positive side of the 90° line)
- `θ = 90°` → `w·x = 0` (`x` sits right on the perpendicular line)
- `θ > 90°` → `w·x < 0` (`x` lies on the negative side)

The set of all points satisfying `w·x = 0` is therefore the line through the origin perpendicular to `w`. A zero-bias linear classifier uses this split directly; adding a learned bias `b` shifts the same line parallel to itself to `w·x + b = 0`.

## Raw Dot Product vs Cosine Similarity

Because `w·x = |w|·|x|·cos θ` blends angle and length into one number, scaling `x` by any positive factor `c > 0` scales the score by `c` while leaving `θ` and `cos θ` untouched. That creates a real engineering choice:

| Metric | Formula | What happens when `\|x\|` doubles | When to use |
| --- | --- | --- | --- |
| **Raw dot product** | `w·x = \|w\|\|x\|·cos θ` | Positive score doubles (negative doubles in magnitude; 0 stays 0) | Inside models where magnitude carries learned signal (linear classifiers, neuron pre-activations, attention logits) |
| **Cosine similarity** | `cos θ = (w·x) / (\|w\|\|x\|)` | Unchanged (angle only) | Ranking direction similarity across vectors whose lengths are arbitrary (e.g., text embeddings normalized before indexing) |

Among positive matches, raw dot product lets a long, poorly aligned vector outscore a short, well-aligned one. Use cosine similarity when length is an artifact of how vectors were produced, and keep raw dot product when magnitude is part of the learned scoring rule (noting that larger length does not automatically mean calibrated confidence).

## Worked Example Step by Step: w = (3, 1) and x = (1, 2)

Every number below can be verified by hand:

1. **Multiply matching coordinates and sum.** `w₁·x₁ = 3 × 1 = 3` and `w₂·x₂ = 1 × 2 = 2`, giving `w·x = 3 + 2 = 5`. Each entry of `w` weights the corresponding entry of `x`.
2. **Compute lengths by Pythagoras.** `|w| = √(3² + 1²) = √10 ≈ 3.16` and `|x| = √(1² + 2²) = √5 ≈ 2.24`.
3. **Check the angle and signed shadow.** Here `w − x = (2, −1)`, so `|w − x|² = 5` and the Law of Cosines gives `cos θ = (10 + 5 − 5) / (2·√10·√5) = 1/√2 ≈ 0.707`, meaning `θ = 45°`. Dropping a perpendicular from `x = (1, 2)` onto `w`'s line lands at `foot = (1.5, 0.5)` (the exact midpoint of `w`), because `(x − foot) = (−0.5, 1.5)` is perpendicular to `w = (3, 1)`. The shadow length is `|foot| = √(1.5² + 0.5²) = √2.5 ≈ 1.58`.
4. **Verify coordinates against geometry.** `|w| × shadow = √10 × √2.5 = √25 = 5` (displayed rounded values `3.16 × 1.58 ≈ 4.99` reflect rounding to two decimals). Both paths yield `5`.
5. **Hold the angle, double the length.** Scaling `x` to `2x = (2, 4)` keeps `θ = 45°` and `cos θ ≈ 0.707` fixed, while the shadow doubles (`1.58 → 3.16`) and the score doubles (`5 → 10`). If doubling would exceed the ±5 plot, halving `x` to `x/2` shows the same linear scaling in reverse.
6. **Hold the length, sweep the angle.** Keeping `|x′| = √5` fixed and turning `x′` relative to `w` sweeps both the shadow and the score through `[−|w||x|, +|w||x|]`:
   - `0°` (aligned): shadow `+2.24`, score `+√50 ≈ +7.07` (maximum)
   - `45°` (matches `x`): shadow `+1.58`, score `+5`
   - `90°` (perpendicular): shadow `0`, score `0`
   - `135°` (past 90°): shadow `−1.58`, score `−5`
   - `180°` (opposed): shadow `−2.24`, score `−√50 ≈ −7.07` (minimum)
7. **Read the sign and boundary.** Because `w·x = 5 > 0`, `x` falls on the positive side of the perpendicular line `w·x = 0` (`3x₁ + x₂ = 0`). Positive rescaling of `w` or `x` cannot move `x` across that line; adding a bias `b` shifts the line parallel to `w·x + b = 0`.

## Time and Space Complexity of the Dot Product

Computing `w·x` for `d`-dimensional vectors takes `d` multiplications and `d − 1` additions: **O(d) time** and **O(1) extra space**. No general algorithm can read all `d` coordinates faster than linear time. Real workloads run huge batches of dot products, such as every query–key pair in self-attention or millions of candidate embeddings in vector search, so production code delegates them to vectorized BLAS / GPU kernels like `np.dot` and `torch.matmul` rather than an interpreted loop.

## Dot Product Edge Cases

- **Zero vector.** If `w = (0, 0)` or `x = (0, 0)`, the dot product is `0`, but angle and `cos θ = (w·x) / (|w|·|x|)` are undefined because the denominator is `0`. The interactive editor rejects `(0, 0)` for this reason.
- **Perpendicular vectors.** Nonzero vectors like `w = (3, 1)` and `x = (−1, 3)` have `w·x = −3 + 3 = 0` and zero shadow. Zero means "no component along `w`", not a zero input, which is why `w·x = 0` serves as a clean boundary.
- **Opposed vectors (`θ > 90°`).** For `x = (−1, −2)`, `w·x = −5 < 0` and the shadow falls behind `w`. A negative score signals the opposite side of the boundary rather than an error.
- **Collinear vectors (`0°` and `180°`).** Since `cos θ ∈ [−1, 1]`, the Cauchy–Schwarz bound guarantees `−|w||x| ≤ w·x ≤ +|w||x|`, hitting the extremes only when the vectors lie on the same line.
- **Scaling both vectors.** Scaling `x` by `c` multiplies `w·x` by `c`; doubling both `w` and `x` quadruples the score. Multiplying by a negative scalar flips the arrow and reverses the sign.

## Common Dot Product Mistakes

- **Cross-multiplying slots.** `w₁x₂ + w₂x₁` is not the dot product; only matching coordinates multiply. The signed difference `w₁x₂ − w₂x₁` is the 2-D cross product (signed parallelogram area), which peaks at 90° where the dot product is `0`.
- **Adding instead of multiplying.** Summing `wᵢ + xᵢ` yields `sum(w) + sum(x)`: doubling `x` doubles only `sum(x)` (not the total unless `sum(w) = 0`), and `w` stops acting as a per-coordinate weight.
- **Confusing dot product with distance.** A large positive `w·x` reflects alignment and magnitude, not closeness; two points far apart along the same ray have a huge dot product.
- **Comparing raw scores across unequal lengths.** If you want pure directional similarity, divide by `|w|·|x|` (or normalize vectors beforehand) instead of ranking raw `w·x`.
- **Treating negative scores as failures.** Negative values carry half the geometric information: they place an input on the opposite side of `w·x = 0`.
