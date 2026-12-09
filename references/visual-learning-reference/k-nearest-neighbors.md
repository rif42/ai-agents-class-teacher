---
title: "k-Nearest Neighbors"
description: "Classify by the majority vote of the nearest labeled points — no training step."
source: https://vizlearn.app/ai/classical-ml/k-nearest-neighbors
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# k-Nearest Neighbors

Basic k-Nearest Neighbors fits no parametric decision function. It stores the labeled points, and when a query arrives it measures the distance to each stored point, sorts the list nearest-first, and classifies the query by majority vote among the k nearest neighbors. There are no learned weights, no fitting loop, and no model object beyond the stored data.

The other classifiers in this collection fit their parameters before a query arrives and then evaluate a fixed formula on it; kNN defers its computation until query time.

The parameter k appears in only one line of `knn_predict`, the slice `dists[:k]`. For the same query, changing k reuses everything `rank` computed (the same distances and sorted order) and moves only the cutoff in that list. Yet that single cutoff determines the prediction. In the default run, the same query changes class between k = 1 and k = 3: the k = 1 decision map forms an island around a single mislabeled point, while k = 9 removes the island and also absorbs a real two-point outpost. Small k overfits individual points, while large k washes out local structure.

## The Model Is the Data

A linear classifier compresses its training set into a small set of parameters and discards the points. kNN takes the opposite approach: it retains every stored point without compression. There is no training loss, no gradient, and no convergence step. In the brute-force version, setup only stores the data, though preprocessing or building a neighbor index can add upfront work.

Computation happens at query time instead. Each prediction visits all N stored points: N distance calculations followed by a sort. On this lesson's 14 points that cost is negligible, but on a million points it dominates prediction time, so production systems often place an index in front of the search. Exact indexes (such as a KD-tree or ball tree) return the exact nearest neighbors and can avoid a full scan on favorable data, though worst-case and high-dimensional queries may still approach a full scan. Approximate indexes (such as HNSW or IVF) trade exactness for speed: they usually find the same neighbors, occasionally miss one, and make billion-vector retrieval practical. All of these structures accelerate the same brute-force definition shown here.

The distance metric here is Euclidean distance, d = √((p₁−q₁)² + (p₂−q₂)²). That formula assumes the axes use comparable scales: if one feature is measured in meters and another in millimeters, the millimeter axis can dominate the squared differences. Feature rescaling is preprocessing rather than part of the algorithm itself, yet running raw kNN on unscaled features often produces poor neighbors without any visible error.

These properties define where kNN works best: a modest number of stored points, standardized features, and low enough dimensionality for distance to remain informative. Under those conditions it is a strong baseline because it adapts to arbitrary decision shapes without assuming a parametric boundary. Outside that regime it degrades without raising errors: queries slow down and nearest neighbors become less informative.

## What k Actually Changes

Because k only moves the cutoff, its entire effect can be read from one sorted list. At k = 1 the voting set is a single point, so whichever neighbor is closest (whether valid or mislabeled) determines the label alone. At k = N the voting set is the full dataset, so every query receives the global majority class regardless of location (assuming one class holds a strict majority) and proximity no longer matters. On noisy data like this lesson's, useful values of k lie between those extremes, trading noise resistance against local resolution: a larger voting set can outvote isolated mislabeled points, and by the same mechanism it can outvote genuine small structures that lose their local majority among the k nearest points.

The default dataset demonstrates both failure directions at once. One mislabeled B point sits deep inside A territory, while two accurately labeled A points form a small outpost beside B's cluster. Setting k = 1 follows the mislabeled point; setting k = 9 erases the outpost. The algorithm has no way to distinguish noise from a genuine small cluster other than whether a class holds a local majority among the k nearest neighbors, and k sets that threshold. Selecting k is a validation problem: evaluate accuracy across candidate values of k on held-out data rather than on the stored set.

## The Decision Boundary kNN Never Draws

A linear classifier stores its boundary explicitly as numeric parameters, whereas kNN stores no boundary, only points and a voting rule. You can still visualize the induced boundary by evaluating the distance-sort-slice-vote procedure across a grid of locations on the plane and tinting each cell by its predicted class. The animation samples a 55 × 55 grid for display; the true decision boundary lies wherever the majority vote flips, and the grid cells only approximate it.

The shape of that map reflects k directly. At k = 1 it forms the Voronoi diagram of the stored points: each point governs the region closer to it than to any other point, mislabeled points included. Because each stored point is its own nearest neighbor (when no conflicting labels share identical coordinates), training accuracy is 100%, yet every bad label creates an island of wrong predictions around it. As k increases, the boundary smooths out and small regions merge into their surroundings; at k = N the entire plane takes a single color (and near N it usually does too, unless the classes are nearly tied in count).

This map also contrasts kNN with the linear-classifier lesson, where no choice of (W, b) can give one class two disconnected islands because argmax regions are convex. The **Two islands** preset supplies that non-convex layout, and k = 3 preserves both islands because local majority votes do not require half-planes or convexity. Raising k to 13 on the same dataset merges both islands into the global majority; here the limit is the neighborhood size rather than geometric convexity.

## k-Nearest Neighbors Step by Step

The default run stores 14 points: 8 labeled A and 6 labeled B. Six A points sit across the upper half of the plane and five B points cluster in the lower right. One point at (−1, 3) is labeled B despite sitting inside A territory (a labeling mistake, drawn identically to every other B point with no special marker), and two accurately labeled A points at (0, −3) and (1, −4) form a small outpost beside B's cluster. The query is q = (−1, 2) with k = 3.

**Setup** (beat 1). The 14 points appear in their class colors alongside q, which is drawn hollow because it has no class yet. There are no learned parameters, weights, or boundaries; as the status panel and the absence of a training function indicate, the stored points are the model.

**Measure** (beat 2). Fourteen dashed segments connect q to every stored point, and the left-hand list populates with fourteen distances in storage order. The closest is the mislabeled point at (−1, 3) with d = 1.00; the two A points at (−2, 3) and (−2, 1) sit at d = 1.41; the farthest point in B's cluster is over 7 units away. Computing all fourteen distances represents the full per-query cost.

**Sort** (beat 3). The rows glide into rank order, nearest first. The mislabeled point takes rank 1. Ties sort the way Python sorts `(d, y)` tuples: by distance, then by label, A before B.

**Select and vote** (beats 4–5). A heavy cutoff line drops below row 3 so only the top three rows vote: B, A, and A (the mislabeled point and two A neighbors). On the plane, a dashed circle passes through the third-nearest point, corresponding geometrically to the list cutoff. The tally finishes at A 2 : 1 B.

**Verdict** (beat 6). q fills with A. Three stored points decided that; no learned score function was evaluated; the distance and vote formulas supplied the decision.

**The k = 3 map** (beat 7). The plane fills with each location's predicted class: A occupies the upper left, B occupies the lower right, and the two-point outpost keeps its own small A region inside B's side. The border emerges wherever the majority among the three nearest neighbors changes.

**Re-slice to k = 1** (beats 8–10). The cutoff line moves up to row 1 and the circle shrinks to the single nearest point. None of the distances or ranks change (the code highlight stays on the single line `top = dists[:k]`), yet the tally becomes B 1 : 0 and q flips to B because the sole voter is the mislabeled point. The k = 1 map then renders an island of B around (−1, 3) inside A territory. Every query inside that island inherits the wrong label, even though the map scores 100% on the stored points themselves.

**Re-slice to k = 9** (beats 11–13). The cutoff drops to row 9, the circle expands, and the vote becomes A 6 : 3, outnumbering the mislabeled point and returning q to A. The k = 9 map shows the tradeoff: both the noise island and the outpost disappear. At (0, −3), the nine nearest points contain four A's and five B's, so the surrounding B cluster outvotes the two outpost points, which now appear ringed as errors inside B's region. The map also predicts A at the mislabeled B point, yet leaves that point unringed: error rings count disagreements with accurately labeled points only, measuring lost structure rather than corrected noise. Smoothing itself cannot tell the two apart; the ring rule can do so only because the dataset's ground truth is known.

**The whole dial** (beat 14). Four maps of the same fourteen points appear side by side for k = 1, 3, 9, and 13. The k = 1 map keeps the noise island; k = 3 corrects the island while preserving the outpost; k = 9 loses the outpost; k = 13 turns the entire plane into one color. Polling 13 of 14 points forces every location to include at least 7 A points and at most 6 B points, so every point on the plane predicts the global majority class, A, leaving the five accurately labeled B points ringed as errors. At that extreme, the classifier no longer depends on the query's location.

**Done** (beat 15). The map returns to the configured k = 3 and the prediction to A. The full procedure is store, measure, sort, slice, and vote, with k setting the tradeoff between overfitting at k = 1 and global majority voting at k = N.

## Time and Space Complexity

One query against N stored points in d dimensions costs O(N·d) to compute distances and O(N log N) to sort them (maintaining a size-k heap reduces selection to O(N log k); this lesson runs a full sort so the re-slice steps can inspect the entire list). Space is O(N·d) because the dataset itself is the model. Training performs no arithmetic: setup costs O(N·d) to copy the data and O(N·d) to store it. Exact indexes (KD-trees, ball trees) can cut query cost on favorable large datasets while returning the identical neighbor set; approximate indexes reduce query time further by allowing a small fraction of queries to retrieve a different neighbor set and occasionally a different class.

## Edge Cases

**The query coincides with a stored point.** Its distance is 0 and it takes rank 1. With k = 1, the prediction is that point's label, mistakes included. Distance-weighted variants must handle d = 0 explicitly to avoid dividing by zero.

**Tied distances.** Two points at the same distance sort by label (Python compares the `(d, y)` tuples), and equal-distance points with the same label keep their storage order. A tied vote cannot occur in this lesson because two classes with an odd k always yield a unique majority, which is why the k slider offers only odd values. With three or more classes or an even k, `most_common(1)` breaks ties by first-encounter order, so production code should define an explicit tie-breaking rule.

**k = N.** Every stored point votes, every query receives the dataset's majority class (assuming one class holds a strict majority), and the decision map becomes a single color. The default run's comparison beat already shows this one step below the limit (k = 13 of 14 is monochrome), and the **Majority only (k = 13)** preset runs the full trace at that setting.

**A query far outside the data.** kNN always returns a class: all distances grow, each outward direction settles on a few outer points, and large exterior regions inherit a single label. Like a linear classifier, kNN has no built-in "none of the above" output to signal that a query lies far from all training data.

**Too many dimensions.** This lesson uses two dimensions, where nearest neighbors are geometrically distinct. With many independent features, Euclidean distances concentrate: the nearest and farthest points end up at nearly the same distance, their ratio approaches 1, and the ranking loses discriminative power without raising an error. In high dimensions, reduce dimensionality first (with PCA or a learned embedding) or use a metric suited to the feature space.

## Common Mistakes

**Expecting a training step.** There is nothing to fit. If you are timing kNN, time the queries; "training time" is the time it takes to copy the data.

**Believing a new k recomputes distances.** k appears only in the slice `dists[:k]`. The distances and sorted order are reused unchanged, which is why the animation's re-slice beats highlight a single line of code while every number on the list stays fixed. Moving the cutoff explains the class flip at k = 1 directly.

**Trusting k = 1 because its training accuracy is perfect.** It is perfect here because each point is its own unique zero-distance neighbor; conflicting labels at identical coordinates break that guarantee. The islands on the k = 1 map are what that perfection costs on every query that is not a training point. Judge k on held-out data, never on the points the model stores.

**Feeding unscaled features to a Euclidean distance.** A feature with a large numeric range can dominate the sum of squares, so the "nearest" neighbors end up nearest mostly along that one axis. Standardize features first; the algorithm will not warn you.

**Reading the sampled map's cell edges as the boundary.** The 55 × 55 grid is how the animation draws the map, not how kNN computes. The real boundary is wherever the vote changes, between cell centers as much as on them.
