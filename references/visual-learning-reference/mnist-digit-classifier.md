---
title: "MNIST Digit Classifier"
description: "Draw digits or load real MNIST samples and watch a trained MLP classify them live"
source: https://vizlearn.app/ai/neural-networks/mnist-digit-classifier
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# MNIST Digit Classifier

An MNIST digit classifier maps a 28×28 grayscale image of a handwritten digit to probabilities over `0–9`. On this compact trained multilayer perceptron (MLP, `784 → 25 → 25 → 10`), **dropping MNIST's 20×20 recentering swings the same drawn `8` from 97% right to 60% wrong**, and **real test mistakes still hit >99% softmax confidence**.

Every stroke triggers one live forward pass across 20,475 real trained weights in the browser, updating all 50 hidden units and ten probability bars in real time.

## Why Framing Decides Accuracy Before the Network Even Runs

MNIST training images are not arbitrary 28×28 drawings. Every example in the dataset was cropped to its ink bounding box, scaled to fit inside a 20×20 square, and centered in the 28×28 frame by its center of mass.

Because a small fully connected MLP has no convolutional layers, each first-layer weight stays bound to one fixed pixel coordinate. Draw the same digit off-center, too small, or tall enough to spill past the 20×20 target box, and its ink lands on weights trained mostly for empty margin.

- **With Auto-center ON (`20×20`):** the seeded Play `8` scales neatly inside the dashed 20×20 guide and predicts **`8` (97%)**; a small `7` drawn in a corner snaps to center and predicts **`7` (>99%)**.
- **With Auto-center OFF (`raw`):** the exact same Play `8` spills past the 20×20 guide and collapses to **`5` (60%)** with `8` below 1%; the same corner `7` drops out of the guide and fails completely.

## Network Architecture and the 20,475-Weight Forward Pass

Once the 28×28 image flattens into a 784-number vector (`0` for empty background, `1` for full ink), classification runs in three matrix layers:

| Layer | Input → Output | Operation | Weighted connections |
| :--- | :--- | :--- | :---: |
| Hidden 1 | `784 → 25` | `z₁ = x·W₁ + b₁`, then `ReLU(z₁)` | 19,600 |
| Hidden 2 | `25 → 25` | `z₂ = a₁·W₂ + b₂`, then `ReLU(z₂)` | 625 |
| Output | `25 → 10` | `logits = a₂·W₃ + b₃`, then `softmax` | 250 |

Total weighted multiply-adds equal `19,600 + 625 + 250 = 20,475` (excluding biases, ReLU clamps, and softmax). ReLU zeroes every negative weighted sum (`−z → 0`), and softmax exponentiates the ten raw logits so their probabilities sum to 1. Because 20,475 operations finish in under a millisecond in JavaScript, the browser re-evaluates the entire network at 60 fps as you draw.

## MNIST Digit Classifier Step by Step

The canvas opens blank, with the network held in a quiet wireframe until ink arrives. Pressing **Play** draws a continuous stroke that builds from a slanted `1`, bends through a `6`/`2` split, and closes into an `8`. You can also sketch directly on the grid:

1. **You draw.** Your pointer paints soft-edged strokes into a 280×280 ink buffer (10× finer than the 28-pixel grid) so curves stay smooth instead of blocky.
2. **Two downsamples run.** The main grid shows a direct box-averaged 28×28 copy as drawn. The smaller **"what the network sees"** preview below it shows the exact 784-pixel input fed into `forward()`, overlaid with MNIST's dashed 20×20 target box. When **Auto-center** is on, ink is scaled into that 20×20 box and centered by mass; when off, raw pixels pass straight through.
3. **784 pixels flow into hidden layer 1.** Each of the 25 hidden neurons computes its signed sum `z`: dark circles mark positive sums (`active (+)`, passing through ReLU) and blue circles mark negative sums (`clamped to 0 (−)`). Green wires mark positive weights (`+weight`) and magenta wires mark negative weights (`−weight`), brightening in proportion to the live signal `|a·w|` they carry.
4. **Hidden layer 2 scores `0–9` and softmax votes.** Ten logits become ten output circles and proportional horizontal probability bars. Top-1, runner-up, and all ≥1% classes stay labeled so split probability mass remains visible.
5. **You probe breaking points.** Toggle **Off (raw)** on the Play `8` or a corner drawing to see framing fail in place, compare against the ten real correctly classified MNIST test samples (`0–9`), or click the four **Confident misses** (`0 → 8`, `4 → 9`, `7 → 2`, `9 → 3`) to see wrong predictions flagged in red next to their true label.

## Why >99% Softmax Confidence Can Still Be Wrong

This MLP stores no saved image of a "3" or a "7". Its knowledge is spread across all 20,475 weights, whose positive and negative pixel combinations push one class logit above the other nine on training digits. Individual hidden units rarely match a clean human label like "top loop"; interpretable meaning emerges only at the ten output digits.

Softmax measures **how far the winning raw logit beat the other nine**, not calibrated accuracy. Because `exp(logit)` amplifies large score gaps and the ten fixed classes have no "unsure" or "not a digit" option, a scribble, letter, or awkward test digit can still push one class above 99%. The four **Confident misses** (`0 → 8`, `4 → 9`, `7 → 2`, `9 → 3`) are genuine MNIST test images where this exact model assigns >99% (or 99%) probability to the wrong digit. The companion [Forward Propagation](https://vizlearn.app/ai/neural-networks/forward-propagation) lesson walks through these exact weights one layer at a time.

## Edge Cases in MNIST Digit Classification

- **Off-center, tiny, or oversized drawings.** With **Auto-center** on, bounding-box scaling and center-of-mass framing align most strokes inside the 20×20 guide. With it off, fixed pixel weights have no shift or scale invariance and accuracy drops sharply. Even with recentering on, unusual stroke width or handwriting style can still fall outside MNIST's distribution.
- **A blank canvas.** With zero ink, the stage keeps the network dormant instead of presenting the model's all-zero bias output (`5` at 26%) as a real classification.
- **Faint strokes.** Recentering relies on non-zero pixels to find the ink bounding box; marks too faint to register leave the network reading near-zero input.
- **High-confidence misses on real test images.** Compare **"what the network sees"** first. Some errors come from unusual loops or tails (like the hooked `0` misread as `8` at >99%), showing a genuine decision-boundary mistake rather than a broken drawing tool.

## Common Mistakes with Digit Classifiers

- **Expecting production accuracy from a 25 + 25 MLP.** Without convolutional neural networks (CNNs) or spatial pooling, a compact fully connected network has no built-in translation or shape invariance beyond what its fixed pixel weights memorized.
- **Blaming the canvas for split probabilities.** A leaning stroke halfway between `1` and `7` is ambiguous to humans too; split probability bars are more honest than a forced >99% guess.
- **Reading one dark hidden circle as a named feature detector.** A single active unit rarely means "found a loop"; the decision comes from the weighted combination of the whole layer.
- **Treating >99% softmax as a 99% accuracy guarantee.** High softmax reflects a wide gap between raw logits, not a calibrated promise that 99 of 100 similar inputs will be classified correctly.
