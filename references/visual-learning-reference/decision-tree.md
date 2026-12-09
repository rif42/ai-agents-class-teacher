---
title: "Decision Tree"
description: "Split the data one feature at a time, choosing the split that reduces impurity."
source: https://vizlearn.app/ai/classical-ml/decision-tree
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Decision Tree

A decision tree classifies by asking one threshold question at a time (is this coordinate ≤ this value?) and choosing each question greedily as the argmax of information gain over every candidate cut. Training recursively splits the data into purer regions; prediction walks the questions from root to leaf and returns that leaf's majority vote.

The trained model is a flowchart. Like twenty questions, a well-balanced split rules out roughly half the remaining possibilities, and the best question is the one that removes the most uncertainty. A decision tree applies that idea to a scatter plot, with entropy scoring each candidate question. Because every allowed question tests one coordinate against a threshold, the partitioned map is always a set of axis-aligned rectangles, bounded by the depth budget that stops the recursion.

## How a Decision Tree Works

A region holding a A-points and b B-points has entropy H = −p_A·log₂ p_A − p_B·log₂ p_B, measured in bits: 0 when the region is pure and 1 bit at a 50/50 mix. Entropy measures disorder in a region, and a split's **information gain** is the disorder it removes: the parent's entropy minus the size-weighted entropy of the two children.

To generate candidate splits on each axis, sort the distinct coordinate values and take the midpoint between each consecutive pair. Sliding a threshold anywhere inside the same gap produces the same partition, so one midpoint per gap covers every distinguishable cut. Eleven points yield about a dozen candidates in total, which is small enough to evaluate exhaustively. That scan is the cost of training: naively O(d·n²) per node across d axes (two in this animation), compared with O(depth) per prediction, which keeps trained trees fast at inference time. In the animation, these candidate scans appear as two amber bar-profiles along the bottom and left edges of the active region, with one bar per midpoint and height proportional to gain.

At each node, the greedy rule keeps the single highest-gain cut, splits the data, and recurses into each side separately, so the two halves never see each other's points again. Two conditions stop the recursion. A **pure** region has entropy 0, so no split can improve it, and it becomes a leaf predicting its single class. A region at `depth == max_depth` has reached the depth limit and becomes a leaf predicting its **majority** class, whether mixed or pure. Both stops return through the same guard, and the depth limit is where training errors occur.

Three conventions keep every number below reproducible. "Yes" always means ≤, and the yes-branch is the left child. Ties in gain keep the earlier candidate (lower axis first, then lower threshold) because the scan updates the best cut only on a strictly greater score. A tied majority vote predicts class A.

The rectangle map is derived from the sequence of cuts rather than stored directly. Each split line spans only the region of the node that chose it, because that node never saw any other region's points. Together, those local cuts partition the plane into the rectangles that define the model's predictions.

## Decision Tree Step by Step

The default run uses eleven points (six of class A and five of class B), `max_depth = 2`, and query x = (3, 3). Four A points sit in a left block, four B points sit in the bottom-right, and the top-right holds two A points plus one B point at (3, 4), which acts as a noise point.

1. **Root impurity.** 6 A vs 5 B, nearly an even split, with H = 0.99 bits.
2. **Scan x₁.** Six vertical candidates. The best is x₁ ≤ −0.5, with gain = 0.99 − (4/11)·0 − (7/11)·0.86 = 0.44 bits, because its left side is pure A.
3. **Scan x₂.** Seven horizontal candidates. The best, x₂ ≤ −2.5, gains 0.24 bits, so x₁ wins.
4. **Split.** Commit x₁ ≤ −0.5. The plane divides into two rectangles, and the tree gets its root question.
5. **Left child.** All four points are A, giving entropy 0. It commits as a pure leaf predicting A, and the rectangle takes A's color.
6. **Right child.** With 2 A and 5 B, H = 0.86. Scanning its candidates gives a best x₁ gain of 0.08 and x₂ ≤ 0.5 with gain 0.47. Commit x₂ ≤ 0.5; the cut spans only the right rectangle because this node partitions only the points on the right side.
7. **Bottom-right leaf.** Four B points, entropy 0, pure leaf predicting B.
8. **Top-right leaf.** 2 A and 1 B remain mixed, but this node is at depth 2 and hits the budget. By majority vote it predicts A, leaving the noise point at (3, 4) misclassified inside an A rectangle. Final score: 3 leaves, 1 error out of 11.
9. **Predict x = (3, 3).** At the root, x₁ = 3 > −0.5, so go right. Next, x₂ = 3 > 0.5, so go up into the impure leaf. The leaf predicts A by 2 votes to 1 based on its training counts.

## Why Decision Trees Overfit

The misclassified point at (3, 4) shows how overfitting begins. Re-run the same data with `max_depth = 3` (the "One more level" recipe), and the greedy scan inside the top-right region chooses x₂ ≤ 3.5 with gain 0.92, separating the two A points from the single B point. That split carves a narrow strip around one noise point. Training errors drop to zero, while the new leaf rests on a single supporting point. Any future query landing in that strip receives a prediction backed by one observation.

Depth controls the tradeoff between underfitting and memorization in both directions from the default. At depth 1, the entire right half becomes one majority-B leaf and misclassifies the two top-right A points, giving 2 errors from underfitting. At depth 2, the tree accepts 1 error while keeping every region supported by multiple points. At depth 3, it reaches 0 training errors by isolating the noise point in its own leaf. Training data alone cannot identify which depth generalizes best, because training error cannot increase as this fixed greedy tree is extended (though it may stay unchanged). Detecting overfitting requires a held-out test set, covered in the [training loop](https://vizlearn.app/ai/neural-networks/training-loop) lesson. In practice, systems control tree complexity through pruning, a minimum sample count per leaf, or averaging many trees in a forest.

## Rectangles Against Straight Lines

Each model family represents some decision boundaries compactly and struggles with others. The two dataset presets illustrate both sides of that inductive bias.

The **Two islands** preset reuses the point layout from the end of the [linear classifier](https://vizlearn.app/ai/classical-ml/linear-classifier) lesson, with its three classes collapsed to two: one class occupies two opposite corners and the other class lies between them. A linear model cannot separate both corners because its decision regions are convex, and the corridor between the two islands belongs to the other class. A decision tree separates them in two cuts: x₁ ≤ −1.5 isolates one island, and x₂ ≤ 1.5 isolates the other, reaching zero errors because a union of rectangles does not need to be convex. This run also demonstrates the tie-break rule: both axes' best cuts gain 0.31, so the earlier axis wins.

The **One slanted line** preset shows the opposite case. Eight points are separated by the slanted line x₂ = x₁, a single cut for a linear model (shown as a dashed ghost on the finished map). Because the tree can only make axis-aligned cuts, the greedy splits form a staircase (x₁ ≤ −3, then x₂ ≤ −1, then x₁ ≤ 1), and after three cuts at depth 3 one point still sits on the wrong side. Approximating a diagonal boundary requires multiple rectangular steps and still leaves an error. Both presets use the same greedy algorithm; performance depends on how well the data's true boundary matches axis-aligned splits.

## Edge Cases

- **Pure region before the depth budget runs out.** The entropy-0 guard fires first and the leaf commits early; the default run's left block does this at depth 1.
- **Depth stop on a mixed region.** The node predicts the majority class, leaving minority points misclassified, as in the top-right leaf at depth 2 or the entire right half at depth 1.
- **An axis with one distinct value.** With no midpoints or candidates on that axis, the other axis must supply the split. If neither axis offers a cut, a general implementation must return a majority leaf even when labels conflict at identical coordinates; these datasets contain no such conflicting duplicates.
- **Tied gains.** Tie-breaking is deterministic: lower axis first, then lower threshold. The islands root shows an on-screen tie.
- **Tied majority vote.** By convention, a tie predicts class A.

## Common Mistakes

- **Reading the rectangle map as something the tree stores.** The tree stores threshold questions, and the rectangles are implied by those questions. That is why a split line never crosses into a sibling's region.
- **Trusting a leaf built from one point.** The split with gain 0.92 had the highest score in the run, yet it memorized a single noise point. Leaf support (how many training points back a leaf) matters more than the gain that created it.
- **Treating zero training error as success.** Any tree can reach zero training error on consistent data given enough depth. That score reflects model capacity rather than generalization.
- **Expecting greed to find the smallest tree.** Greedy search locks in the locally best cut; on the diagonal preset, it opens with a cut that separates a single point because no axis-aligned cut scores higher. Optimal tree construction is NP-hard, so greedy splitting is a practical heuristic rather than a global optimum.
- **Reading leaf proportions as calibrated probabilities.** "A, 2 of 3" is a raw training count over a small region, not a calibrated 67% probability.

## A Note on Simplification

This lesson uses a small ID3-style tree so every number can be checked by hand: entropy and information gain (some libraries use Gini impurity instead, which can rank candidate cuts differently), midpoint thresholds on two features, a depth cap as the only regularizer, and eleven integer points. The mechanism generalizes directly to d features: every question still tests one coordinate against one threshold, partitioning the space into axis-aligned hyperrectangles. That structure makes trees well suited to tabular data, where features arrive mixed and unscaled and a root-to-leaf path reads as an auditable rule. Production implementations (CART, sklearn) also support continuous targets, missing values, cost-complexity pruning, and minimum-leaf-size constraints, and are commonly deployed in ensembles (random forests, gradient boosting) to average out the variance of a single tree.
