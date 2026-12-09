---
title: "Principal Component Analysis"
description: "Project data onto the directions of greatest variance to shed dimensions."
source: https://vizlearn.app/ai/classical-ml/pca
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Principal Component Analysis

Principal component analysis reduces the dimension of a dataset by projecting it onto the directions of greatest variance. It centers the data, builds the covariance matrix, and takes its eigenvectors: the first principal component is the eigenvector with the largest eigenvalue, and that eigenvalue is the variance captured along it.

After centering the data, any chosen direction splits each point into two orthogonal components: one along the line and one perpendicular to it. By the Pythagorean theorem, the variance along the direction and the variance perpendicular to it always sum to the same total regardless of which direction you choose. Because that total is fixed, maximizing spread along a direction is mathematically equivalent to minimizing the perpendicular reconstruction error.

## How Principal Component Analysis Works

Centering comes first because lines through the origin measure distance from (0, 0), not from the data's center. Consider twelve rocks measured for length and width, with values between 2 and 11 centimetres. Plotted on axes through the origin, the cloud sits in the upper-right quadrant, away from (0, 0). Summing the squared projections onto a line through the origin mixes the cloud's spread with how far its mean sits from (0, 0), which depends on the coordinate origin rather than the data. Subtracting the mean from every row shifts the cloud onto the origin without changing its shape. Once centered, the sum of squared projections onto a unit direction through the origin, divided by n − 1, equals the sample variance along that direction.

Fix a unit direction `u` and project each centered point onto it. Each projection is the foot of a perpendicular dropped from the point to the line, with coordinate `x·u` along the line. The sample variance of those twelve coordinates is the captured variance `v(u)`. The remaining perpendicular distances, squared and divided by the same n − 1 denominator as the sample covariance, give `r(u)`: the reconstruction error incurred by keeping only the coordinate along `u` and discarding the perpendicular component.

Each point forms the hypotenuse of a right triangle whose legs are those two components, so `v(u) + r(u) = trace(C)` for every `u`, where `trace(C)` is the total variance of the data and does not depend on `u`. On these twelve rocks, that total is 14.55 cm². Every direction splits 14.55 cm² into two parts that sum back to 14.55 cm², so maximizing `v(u)` is the same problem as minimizing `r(u)`.

The *perpendicular* distance distinguishes PCA from linear regression. Linear regression measures residuals vertically, `y − ŷ`, because it predicts `y` from `x` and penalizes error in `y`. PCA predicts neither variable: both coordinates are input measurements on equal footing, so reconstruction error is the shortest (perpendicular) distance from each point to the line.

Sweeping the angle shows how `v(θ)` rises and falls, and the lesson runs that sweep first to make the curve visible. Computing the optimum does not require a search. All directional spread information sits in the 2 × 2 sample covariance matrix `C = XᵀX / (n − 1)`, whose diagonal entries hold each feature's variance and whose off-diagonal entries hold how the two move together. For any unit direction `u`, `v(u) = uᵀCu`. Maximizing `uᵀCu` over unit vectors is an eigenvalue problem with a closed-form solution: the optimal direction is the eigenvector of `C` with the larger eigenvalue, and that eigenvalue equals the variance captured along it. The eigendecomposition yields two perpendicular directions whose eigenvalues sum to `trace(C)`, splitting the total variance at its largest ratio.

When implementing this in code, note the indexing convention: mathematical notation labels the first component `u₁` or PC1 (1-based, largest variance first), whereas `np.linalg.eigh` returns eigenvalues in ascending order, so without re-sorting that vector is its last column, `vecs[:, -1]`.

## Principal Component Analysis Step by Step

The default run uses twelve rocks measured in integer centimetres, starting with a trial direction of θ = 0°. Projecting onto θ = 0° keeps only the first coordinate and drops the second column, setting a baseline before comparing against the principal component.

1. **The raw data.** Twelve points sit in the upper-right quadrant, with their mean marked at (6, 5). The origin sits in empty space away from the data.
2. **Center.** Subtracting (6, 5) from every row shifts the cloud onto the origin and tightens the frame. The rock measured (6, 5) lands on the origin and stays there for the rest of the run because it equals the mean and contributes zero spread in any direction.
3. **Price θ = 0°.** Twelve projection feet drop onto the horizontal axis, and twelve dashed segments show the perpendicular gaps. Keeping only the first measurement captures 9.27 cm² of variance; the perpendicular spread is drawn on screen before it is tallied.
4. **The budget.** Eleven rocks fade, isolating the rock whose right triangle has the largest area at this angle. The rock measured (11, 9) centers to (5, 4): its coordinate along the line is z = 5, its perpendicular miss is r = 4, and its squared norm is the hypotenuse, ‖x‖² = 25 + 16 = 41. Rotating the line changes z and r while leaving the hypotenuse fixed. Summing over all twelve rocks and dividing by n − 1 gives 9.27 + 5.27 ≈ 14.55 cm² (each value is rounded on its own; exactly, 102/11 + 58/11 = 160/11). The budget bar appears with pinned outer endpoints that stay fixed for the rest of the run.
5. **Sweep, 20° at a time.** The line rotates through nine directions and plots a dot for each on the `spread(θ)` panel. Inside the constant-width budget bar, the split shifts across angles: 88.25% at 20°, a peak of **94.86% at 40°**, then down through 80.47% at 60°, 51.83% at 80°, and a floor of 5.78% at 120° (the direction perpendicular to the main trend of the data). Rising back to 32.81% at 160° completes one full hump over 180°.
6. **Covariance.** The trial line and projections clear. One pass over the data computes the four entries of `C = [[9.27, 6.27], [6.27, 5.27]]`. Its top-left entry, `C₁₁ = 9.27`, matches the θ = 0° sample already plotted on the curve.
7. **The curve.** The exact curve `v(θ) = trace(C)/2 + d·cos(2(θ − θ₁))` is drawn behind the nine dots, passing through all of them. Because `v(u) = uᵀCu` returns any direction's captured variance in closed form, those four matrix entries determine every angle the sweep sampled and every angle between them.
8. **Eigen.** Eigendecomposing `C` yields the maximum directly without scanning the curve: **θ₁ = 36.16°**, capturing **λ₁ = 13.86 of 14.55, or 95.26%**, with λ₂ = 0.69 left over. The nine sweep samples bracketed 36.16° without hitting it; the closest angle, 40°, fell 0.4 percentage points short.
9. **Project.** The axes rotate by −36.16° so `u₁` lies horizontal. Pairwise distances stay unchanged while each rock gets new coordinates (z₁, z₂), measuring its position along and perpendicular to the principal direction.
10. **Reduce.** Setting every z₂ to zero collapses the cloud onto the z₁ axis. Each rock now uses one number instead of two while retaining 95.26% of the original variance. The rock at the origin does not move because its z₂ was already zero.
11. **Reconstruct.** Rotating back rebuilds each rock as `x̂ = z₁·u₁ + mean`. Every rebuilt rock lands on one line, and the gap between it and the original point equals the deleted coordinate. Sample-normalized residual scale: `√λ₂ = 0.83 cm`. The per-point RMSE uses n instead of n − 1 and is `√((n − 1)λ₂/n)`.
12. **Compare.** Both reductions store one number per rock. Dropping the second *column* gives a sample-normalized residual scale of 2.30 cm, whereas dropping the second *component* gives 0.83 cm (2.8 times smaller) because PCA aligns the kept axis with the data rather than keeping an original coordinate axis.

## What PCA Is Actually For

PCA serves four common purposes. **Compression** stores k numbers per row instead of d with a known reconstruction error, as in the last two steps. **Visualization** projects high-dimensional data (such as a hundred features) onto the top two components to inspect structure in 2D. **Decorrelation** produces uncorrelated coordinates by construction, which helps downstream models sensitive to collinear inputs. **Denoising** drops low-variance tail components when the signal carries high variance and the noise does not; the second failure case below shows what happens when that assumption fails.

Across all four uses, fit the transform on the training set only. The mean, per-feature standard deviations, and principal components are estimated from data, so computing them on the full dataset before splitting leaks test information into training. Fit `StandardScaler` and `PCA` on the training fold, apply both to the test fold, and treat k as a hyperparameter like any other.

## Why the Explained Variance Ratio Can Lie

Standard PCA implementations report the explained variance ratio `λ₁ / (λ₁ + λ₂)`, which is 95.26% on the default rock data. Changing one feature's units shows why this number can mislead.

Record width in millimetres instead of centimetres. The physical rocks are unchanged, while the second column is multiplied by 10. That column now dominates the covariance matrix: PC1 swings from 36.16° to **83.19°**, and the reported explained variance *rises to 99.67%*. A higher score accompanies a worse direction because PC1 now reflects "width, in millimetres" rather than the shared trend. PCA maximizes variance, variance carries units, and the feature with larger numerical scale dominates by default.

Scaling each feature to unit variance before running PCA turns the covariance matrix into the correlation matrix. With standardization enabled, the result stops depending on the unit scale: PC1 stays at 45.00° with 94.85% explained variance at every multiplier. Standardization removes unit dependence, so the scale control no longer alters the components.

## When Variance Isn't Information

A second failure mode stems from the variance-only objective itself. Consider twelve samples from two groups arranged along the same broad trend with a slight offset between them. PC1 captures 86.91% of the variance, yet the two groups interleave along it with end-to-end overlap. PC2 accounts for the 13.09% that PCA discards, and it separates the two groups with a clean gap and no overlap.

Standardizing does not fix this (PC1 captures 83.23% and the groups remain fused). PCA is unsupervised: it never sees class labels, so it maximizes total variance rather than class separation. High-variance directions and class-separating directions sometimes coincide and often diverge. When you have labels and want class separation, use a supervised method such as linear discriminant analysis, which maximizes between-class spread relative to within-class spread.

## Time and Space Complexity of PCA

Forming the covariance matrix from n points with d features costs O(n·d²) time; eigendecomposing a d × d symmetric matrix costs O(d³). Projecting all n points onto the top k components costs another O(n·d·k). Space is O(d²) for the matrix plus O(n·d) for the data, so runtime is dominated by O(n·d²) when n > d and by O(d³) when d > n. With d = 2 the eigendecomposition has a closed-form expression you can evaluate by hand; with d in the thousands, the d³ cost pushes production implementations toward the SVD of the centered matrix, which produces the same components with better numerical conditioning.

## Edge Cases

- **A point at the mean:** it centers to the origin, both principal coordinates are zero, and it survives any reduction unchanged. The default data includes one on purpose.
- **A round cloud (λ₁ = λ₂):** the spread curve is flat and every direction captures equal variance, so there is no unique principal direction. Any orthogonal pair is a valid set of eigenvectors; an implementation returning one pair is making an arbitrary numerical choice.
- **A one-dimensional cloud (λ₂ = 0):** all points lie on a single line. Reduction to one component is lossless, explained variance is 100%, and reconstruction is exact.
- **Arbitrary component signs:** `u₁` and `−u₁` are both eigenvectors capturing identical variance. Different libraries, or different versions of the same library, can return opposite signs on the same data. Do not assign meaning to a component's sign; this lesson pins the angle to [0°, 180°) so the display stays stable.
- **Fewer points than features:** with n samples in d dimensions, at most n − 1 eigenvalues can be nonzero. Requesting more components than n − 1 returns numerical noise rather than structure.

## Common Mistakes

- **Reporting a variance as a distance.** λ₂ = 0.69 is in squared units. The sample-normalized residual scale is `√λ₂ = 0.83 cm`; the per-point root-mean-square distance is `√((n − 1)λ₂/n)`. Omitting the square root reports cm² as cm, overstating errors above 1 and understating errors below 1.
- **Skipping centering.** Without centering, the first component tends to point toward the data's mean rather than along its spread because the mean's distance from the origin dominates. Common PCA libraries center by default, while related matrix decompositions may not, making centering easy to overlook when switching tools.
- **Running PCA on raw features with different units.** Millimetres dominate centimetres and dollars dominate percentages, turning the first component into an artifact of unit choice. Scale features to unit variance unless they share comparable units.
- **Reading a high explained-variance ratio as a good representation.** The ratio measures variance concentration rather than usefulness. The millimetres run scores 99.67%, yet mapped back to centimetres its direction keeps less of the rocks' spread than the 95.26% run.
- **Treating principal components as interpretable features.** A principal component is a weighted linear combination chosen for variance, so it need not correspond to a named domain concept. Rotating components for interpretability is a separate technique with its own assumptions.
- **Using PCA when the goal is class separation.** Because PCA ignores labels, the low-variance direction it discards can be the only direction that separates the classes.

## A Note on Simplification

The animation runs standard PCA on two features, the smallest dimension where dimensionality reduction applies. Real datasets carry tens to thousands of features and keep the top k components, where choosing k (typically with a scree plot or cumulative-variance threshold) becomes a separate decision.

Production implementations often compute the same components through a different numerical route. Instead of forming the covariance matrix and eigendecomposing it, many compute the singular value decomposition of the centered data matrix directly; some, such as scikit-learn's `covariance_eigh` solver, still form `C` when there are few features and many rows. The components are identical, while SVD is better conditioned because squaring the data to form `C` squares its condition number. This lesson solves the 2×2 covariance matrix in closed form to make the variances and covariance visible, and on this small well-conditioned example every method agrees to the displayed precision.

Not covered here: whitening (dividing each component by its standard deviation after projection), kernel PCA (applying the same formulation in a nonlinear feature space), and the incremental and randomized variants used when datasets do not fit in memory.
