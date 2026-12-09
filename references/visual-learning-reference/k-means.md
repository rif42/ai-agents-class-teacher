---
title: "K-Means Clustering"
description: "Group points into k clusters by alternating assignment and centroid updates."
source: https://vizlearn.app/ai/classical-ml/k-means
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# K-Means Clustering

**K-means clustering** splits n unlabeled points into k groups by alternating two steps: assign each point to the nearest centroid, then move each centroid to the mean of its members. The loop always stops because every step lowers or preserves **inertia** (total squared distance to each point's centroid), yet a poor starting guess can lock it permanently into a bad partition with no warning.

Teams reach for k-means whenever they need fast grouping without labeled training data, such as segmenting customers by behavior, quantizing image colors into k palettes, or organizing embeddings into coarse buckets. Picture three flags dropped on a field of people standing still: everyone picks the nearest flag, each flag moves to the center of the people who picked it, and the round repeats until nobody switches flags.

## How K-Means Works: Two Moves, One Score

The input has no class labels or answer key. You supply a set of points and a group count k, and the algorithm returns k clusters. On the canvas, points open gray to reflect that unlabeled start.

The algorithm tracks k **centroids**, coordinates in feature space that do not have to sit on any input point, and alternates two moves:

- **Assign.** Every point compares its distance to all k centroids and joins the nearest one. Centroids stay frozen during this pass; for 15 points and 3 centroids, one pass runs 45 distance checks.
- **Update.** Every non-empty centroid moves to the arithmetic mean of the points assigned to it, not the median or a member point.

Both moves optimize **inertia**, the sum over all points of the squared distance to each point's assigned centroid: `Σ ‖point − its centroid‖²`. Because distances are squared, inertia lives in squared units, so an inertia of 28.80 is a summed squared distance rather than an average gap of 28.80 units.

This single score explains why the loop must halt. Assign moves each point to a centroid at least as close as its current one, so inertia cannot rise. Update moves each centroid to its group's mean, the unique coordinate that minimizes summed squared distances for that set of points. Shifting a centroid by offset d away from the mean of m points adds m · d² > 0 to that cluster's summed squared distance, because the signed offsets around the mean sum to zero and cancel the cross term. A tiny 1-D check makes this concrete: for the three values 0, 0, and 9, the mean is 3 with squared error 9 + 9 + 36 = 54, while shifting d = −3 to the median 0 adds 3 · 3² = 27 for a total of 0 + 0 + 81 = 81. Whenever any centroid moves to its new mean, total inertia strictly decreases.

Monotonic descent alone still leaves one loophole: two different labelings could tie at the exact same inertia and bounce back and forth. Suppose (−4, 0) anchors c₀ and (4, 0) anchors c₁, while two symmetric pairs (0, ±2) and (0, ±1) lie on their perpendicular bisector x = 0. Giving (0, ±2) to c₀ and (0, ±1) to c₁ puts the two cluster means at (−4/3, 0) and (4/3, 0); swapping the two pairs keeps both means and total inertia identical, so random tie-breaks can flip labels forever without triggering `new == labels`. Breaking ties deterministically (always pick the lowest-indexed centroid) closes the loop: the assignment becomes a fixed function of the centroids. Because there are only finitely many ways to label n points with k clusters, the loop cannot visit new lower-inertia partitions forever. It must reach a round where nothing changes and hit `break`, with no tolerance threshold or step budget required.

Geometrically, assigning each point to its nearest centroid tiles the plane into a **Voronoi diagram**: a set of regions whose borders are the perpendicular bisectors between pairs of centroids. Every boundary k-means can draw is a straight line, so it can only carve convex, straight-edged cells and cannot separate nested rings or curved crescents.

That geometry defines where k-means fits: numeric features where Euclidean distance is meaningful, and groups that are roughly round, comparably sized, and on comparable scales. Categorical columns, nested rings, elongated strips, or one column with a hundred times the variance of another can distort the clusters in ways no restart fixes. For nested rings or curved shapes use DBSCAN or spectral clustering, for elongated elliptical blobs use Gaussian mixtures, and when bucketing embeddings by angle L2-normalize vectors first.

## K-Means Step by Step

The default run uses 15 points arranged in three blobs (five upper-left, five lower-left, and five stacked vertically on the right) with k = 3. Three starting centroids open down the middle at (0, 2), (0, 0), and (0, −2), outside all three blobs.

1. **Round 1, assign.** Every point joins the nearest centroid. Starting down the center splits the right blob across all three centroids: c₀ takes all five upper-left points plus (4, 3) and (4, 1) from the right (7 points); c₁ takes (5, 0) and (4, −1) (2 points); c₂ takes all five lower-left points plus (4, −3) (6 points). Inertia is **265.00**.
2. **Round 1, update.** Each centroid moves to the mean of its members: c₀ shifts to (−1.57, 3.00), c₁ moves right to (4.50, −0.50), and c₂ moves to (−2.50, −3.33). No labels change yet, and inertia drops to **151.55**. Because the centroids moved, the straight boundaries shift too, leaving three points — (4, 3), (4, 1), and (4, −3) — sitting inside c₁'s new territory while still wearing their old cluster colors.
3. **Round 2, assign.** Those three boundary-crossing points switch to c₁ in the right blob. Every switch shortens its point's distance, so inertia drops to **64.60** and the cluster counts become 5 / 5 / 5.
4. **Round 2, update.** The centroids settle into the centers of the three blobs: c₀ at (−3.80, 3.40), c₁ at (4.20, 0.00), and c₂ at (−3.80, −3.40). Inertia drops to **28.80**.
5. **Round 3, assign.** Zero of 15 points change cluster. The check `new == labels` succeeds and the loop breaks. Repeating the two steps from here reproduces the exact same state forever: a fixed point.
6. **Restart from a bad start (inertia 133.10).** Keeping the exact same 15 points and k = 3, the lesson restarts from three data points: (−4, −4), (4, 3), and (4, −3), placing two seeds inside the right blob and leaving the upper-left blob empty. Three rounds later, zero points switch and the loop stops cleanly at inertia **133.10**, merging the two left blobs into a 10-point cluster (with c₀ stranded in the empty gap between them), isolating (4, 3) as a 1-point cluster, and grouping the remaining four right-side points together. Both results are valid fixed points of the same algorithm.

On the canvas, the left-hand inertia staircase steps strictly downward (orange dots for assign, blue dots for update) and flattens on a dashed floor line when the loop halts. The `clusters` table beneath it tracks point counts and centroid means per step. During an update beat, the shaded Voronoi zones glide with the moving centroids while points hold their pre-update colors, making it clear which points crossed into a new territory before the next assign flips them. At the end, both fixed points stay side by side alongside the odds bar across all sample-point starts.

## Why K-Means Always Stops, and Why That Isn't Enough

Convergence is guaranteed, whereas finding the best clustering is not. Treating "it converged" as "it found the right groups" is the costliest mistake with this algorithm.

Picking any 3 of these 15 points as starting centroids gives C(15, 3) = 455 possible data-point starts (often called Forgy initialization). Exhaustively running all 455 starts shows that 332 (73%) land at inertia 28.80 and recover all three blobs, while **123 (27%) get trapped** at higher local minima, up to 215.53. From inside a single run you cannot tell which happened: a poor local minimum hits 0 switched points and triggers `break` just as decisively as the global optimum.

That is why practical implementations pair two defenses. First, **k-means++** spreads the initial centroids by choosing each new seed with probability proportional to its squared distance from the nearest existing seed, making crowded starts rare. Second, **multi-start restarts** run k-means several times and keep the partition with the lowest inertia. Neither step guarantees the global optimum, yet together they dramatically cut the odds of landing in a bad local minimum.

A reliable workflow follows: scale numeric features first, run multiple starts and keep the lowest inertia, verify that independent runs agree on a stable partition, and choose k with domain knowledge or silhouette scores (how close each point is to its own cluster versus the nearest rival cluster) rather than with inertia. In `sklearn`, k-means++ is the default, while `n_init="auto"` runs only a **single** start under k-means++; set `n_init` explicitly when you want multiple restarts.

## Time and Space Complexity of K-Means

| Cost | Bound |
|---|---|
| One round | O(n · k · d), every point compared against every centroid |
| Working memory | O(n) labels + O(k · d) centroids |
| Rounds, typical | A handful; the default run here takes 2 updates + 1 check |
| Rounds, worst case | Exponential; adversarial 2-D inputs can force exponentially many rounds |
| Finding the global optimum | NP-hard in general; exact solvers apply only to small instances |

Per-round time complexity is predictable: comparing n points in d dimensions against k centroids costs O(n · k · d). The iteration count i is usually small in practice, so textbooks often quote O(n · k · d · i), treating i as an empirical factor rather than a tight worst-case bound.

Notice that the clustering loop is the training (`fit`) phase: the learned parameters are the k centroid coordinates. Labeling a new point afterward costs one O(k · d) pass over the centroids, unlike k-nearest neighbors, which defers all distance work until prediction time.

The animation runs plain Lloyd's algorithm with a 12-round visualization cap (announced in the status bar if ever reached). Lloyd's algorithm itself has no round cap, and none of the built-in configurations comes close to 12 rounds.

## Edge Cases

- **An empty cluster.** If a centroid wins zero points, its mean is undefined. The displayed code guards against division by zero (`if members:`) and leaves the centroid stationary, marked `0 (empty)` in the table. At k = 4 on the default dataset, 75 of the C(15, 4) = 1365 data-point starts leave an empty centroid. Production libraries usually relocate an empty centroid to the point contributing most to inertia.
- **An exact distance tie.** A point equidistant from two centroids joins the lower-indexed one (`d.index(min(d))`). Deterministic tie-breaking keeps assignment a fixed function of the centroids, which the finite-halting proof depends on.
- **Starting at a fixed point.** Placing the initial centroids directly on the three blob means leaves them unmoved on the first update. Because labels initialize as `None`, one assign-update-assign check still confirms convergence cleanly.
- **Coincident starting centroids.** Two centroids at the exact same coordinate hand every point to the lower index and starve the higher one. The centroid grid editor blocks duplicate starting positions for this reason.
- **Non-convex shapes (Two rings).** Two concentric rings share the same center, so no straight Voronoi boundary can separate the inner ring from the outer ring. Every one of the C(18, 2) = 153 two-point starts slices straight through both rings like a pie. When the geometry cannot be expressed by straight cuts, converging tells you nothing about cluster quality.

## Common Mistakes

- **Using inertia to choose k.** The best possible inertia decreases (or stays flat) as k grows: on the default blobs, k = 4 reaches 15.33 versus 28.80 for k = 3 by splitting a real blob in half, and k = n always hits 0. Minimizing inertia over k picks one point per cluster. Use domain constraints, silhouette scores, or the elbow bend (where adding another cluster stops giving large drops) instead.
- **Running k-means once and trusting the output.** A single converged run gives zero evidence about which local minimum it entered. Always run multiple restarts and compare both inertia and partition consistency.
- **Swapping the mean for the median without changing the distance metric.** Because the mean minimizes squared distance while the median minimizes absolute (L1) distance, plugging the median into squared-distance k-means can raise inertia on an update (as the 0, 0, 9 example shows). Pairing the median with L1 assignment gives a different, consistent algorithm: **k-medians**.
- **Assuming clusters will be roughly equal in size.** Nothing in inertia rewards balanced cluster counts. The second default run legitimately converges to sizes 10, 4, and 1.
- **Skipping feature scaling.** Euclidean distance adds every coordinate equally, so a feature measured in dollars (range 0 to 100,000) completely swamps a feature measured in years (range 0 to 10). Standardize features before clustering unless all axes share the same physical scale.

## A Note on Simplification

This lesson runs exact Lloyd's algorithm in the browser: the nearest-centroid assignment, mean update, empty-cluster guard, and exact convergence break match real implementations. To isolate the core loop and its failure modes, it omits production wrappers that sit around Lloyd's loop: k-means++ seeding, automatic multi-start restarts, triangle-inequality acceleration (Elkan's algorithm), mini-batch updates for large datasets, and feature scaling. Fifteen 2-D points also make Euclidean proximity unusually clear; in very high dimensions, pairwise distances bunch together and nearest-centroid separation weakens.
