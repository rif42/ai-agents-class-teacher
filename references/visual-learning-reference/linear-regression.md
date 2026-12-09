---
title: "Linear Regression"
description: "Fit a line to data by minimizing squared error — the simplest learning algorithm."
source: https://vizlearn.app/ai/classical-ml/linear-regression
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Linear Regression

Linear regression fits the line ŷ = m·x + c to a cloud of points by choosing the m and c that minimize the total *squared* error. It is the first machine-learning algorithm most people meet, and one of the models with a closed-form least-squares solution.

Two sums over the data give the slope, one subtraction gives the intercept, and that pair is provably the best of the infinitely many lines you could draw.

The key word in least squares is "squared." Each point's error is charged as a square whose side is its vertical miss: a point 1 unit away pays 1, a point 3 away pays 9, and a point 9 away pays 81. Fitting the line means minimizing the total area of those squares. Seeing the areas directly shows two facts that the formulas alone can obscure: why the optimal line is unique whenever x varies and computable from a few aggregate sums, and why a single outlier far from the trend can pull the fitted line away from the rest of the dataset.

## What "Best Fit" Actually Means

"Best" depends on both the line and the scoring rule used to evaluate it, and the choice of scoring rule shapes the fitted line.

Take one point (x, y) and one candidate line predicting ŷ = m·x + c. The **residual** is r = y − ŷ, the vertical distance between the observed value and the prediction. The gap is measured vertically rather than perpendicularly because the model predicts y from x, so only error in y is penalized. For that reason, swapping the roles of x and y generally produces a different line rather than the same line rotated (the two coincide only when every point lies on one line).

Squaring the residual gives the point's cost, r², which on a 1:1 plot is the area of a square whose side length is |r|. Summing across all n points gives the **sum of squared errors**:

    SSE(m, c) = Σ (yᵢ − (m·xᵢ + c))²

Dividing by n gives the **mean squared error**, MSE = SSE / n, which rescales the total so datasets of different sizes can be compared. Least squares selects the pair (m, c) that minimizes SSE (and equivalently MSE). Other objectives are possible: minimizing Σ|r|, the maximum |r|, or perpendicular distances each defines a different best-fit line on most datasets. Squaring the residuals has specific consequences, which the outlier sequence at the end of this lesson illustrates.

## Why the Answer Needs No Search

SSE(m, c) is a quadratic function in two variables, forming a convex bowl. Provided the x values are not all identical, that bowl has a single minimum, found by setting both partial derivatives to zero. (If every x is identical, the surface degenerates into a trough with no unique minimum; see Edge Cases.) Solving those two equations yields two properties:

**The best line passes through the mean point.** Setting ∂SSE/∂c = 0 forces the residuals to sum to zero, which rearranges to ȳ = m·x̄ + c, or c = ȳ − m·x̄. Regardless of the slope, the fitted line always passes through (x̄, ȳ), even when outliers are present. Fitting the line therefore reduces to finding the slope around a known anchor point.

**The slope is a ratio of two sums.**

    m = Sxy / Sxx     where  Sxy = Σ (xᵢ − x̄)(yᵢ − ȳ)
                             Sxx = Σ (xᵢ − x̄)²

Sxy measures how x and y vary together: positive when above-average x pairs with above-average y, and zero when the centered cross-products cancel. Sxx measures the spread of x alone. The slope is Sxy / Sxx (sample covariance over variance, or co-movement per unit of spread in x). Predicting x from y instead uses Sxy / Syy rather than the reciprocal of Sxy / Sxx, which generally produces a different line and mirrors the same vertical-residual asymmetry algebraically.

The entire computation takes one pass to compute the two means, one pass to compute Sxy and Sxx, one division, and one subtraction, with no iteration, learning rate, or convergence check. Gradient descent applied to the same SSE can converge toward this (m, c) given suitable step sizes and numerical stopping criteria, though iterative search is unnecessary when a direct closed-form solution exists.

## What the Squares Cost You

The area view shows how fast squared error grows with distance. A point 0.2 units from the fitted line has a square of area 0.04. Moving that point at the same x until it sits 9.2 units away increases its miss by a factor of 46, while its squared area grows by a factor of 2116, from 0.04 to 84.64.

When the fit runs again, least squares minimizes the total squared area, and 84.64 of that total comes from one point. Tilting the line toward that outlier yields a large reduction in its square at the cost of smaller increases spread across the other eight points. On the default dataset, the combined squared error of the eight fixed points rises from 1.56 to 21.96 (fourteen times their previous cost) so the moved point's error can drop from 84.64 to 33.64, reducing the total from 86.2 to 55.6. That tilted line is the exact least-squares optimum.

That pull follows directly from the definition of squared error. Squaring gives disproportionate weight to points farthest from the line, making ordinary least squares sensitive to outliers such as a data-entry typo, a broken sensor, or an unusual observation. Standard remedies change the loss function or clean the data rather than changing the solver: minimizing absolute error (Σ|r|, which weights every unit of residual equally at the margin and requires numerical optimization), using Huber loss (quadratic near zero and linear far from zero), or removing the point when evidence shows it does not belong to the modeled population.

To check whether a linear fit or squared loss is appropriate, plot the residuals against x after fitting. Visible structure in that plot (a curve, a widening fan, or one residual ten times larger than the rest) indicates that either the linear model or the squared loss does not match the data. None of those patterns is visible from MSE alone, because a single average compresses all residuals into one number.

## Linear Regression Step by Step

The default run uses nine points,

    (−4,−3) (−3,−3) (−2,−1) (−1,−1) (0,0) (1,1) (2,1) (3,3)   and   P = (4, 3)

chosen so that Σx = Σy = 0, placing the mean point at the origin. The candidate line starts at m = 0, c = 0, which ignores x and predicts the mean ȳ for every point as a zero-information baseline. P is the movable point.

**The question** (beat 1). Nine points lie on a 12 × 12 plane, modeled by ŷ = m·x + c: two parameters, one straight line, and one prediction for every x.

**The candidate** (beat 2). The flat line ŷ = 0·x + 0 appears in amber. A slope of zero ignores x and gives every point the same prediction, ȳ, forming the zero-information baseline a fitted model needs to beat. Before improving this guess, we need a numeric score for its error.

**One miss** (beat 3). A dashed vertical segment drops from P at (4, 3) to the line at ŷ = 0. That gap is P's residual, r = 3 − 0 = 3, measured vertically along the y-axis rather than along the shortest path to the line.

**One square** (beat 4). A red square is drawn on that residual: 3 units on each side, 9 unit² in area. A point twice as far from the line costs four times as much area.

**The whole bill** (beat 5). The other eight squares appear together, each sized by its own miss (9, 9, 1, 1, 0, 1, 1, 9, 9). Their combined area measures how poorly the line fits the data.

**One number** (beat 6). Summing the areas gives SSE = 40; dividing by 9 gives MSE = 4.44. The right-hand header keeps this baseline visible as the benchmark to beat.

**The anchor** (beat 7). A cross marks (x̄, ȳ) = (0, 0). Every optimal line passes through this point, which is the geometric meaning of c = ȳ − m·x̄. Because the flat guess already passes through (0, 0), only the slope needs to change.

**The tilt** (beat 8). The left-hand ledger computes Sxy = 48 and Sxx = 60, giving m = 48 / 60 = 0.8 while the plot stays still during the derivation.

**The swing** (beat 9). With c = ȳ − m·x̄ = 0, the line rotates from slope 0 to 0.8 as a pure pivot around the mean cross, because both lines pass through it. Each square recomputes every frame as the line turns, and the total red area shrinks.

**The verdict** (beat 10). The amber guess returns as a dashed ghost, and the meter adds a second bar. The baseline line has SSE 40 and MSE 4.44; the fitted line has SSE 1.6 and MSE 0.18, twenty-five times less area. No other (m, c) achieves a lower SSE on these points.

**The fling** (beat 11). P drops from (4, 3) to (4, −6) at fixed x while the line stays fixed so the change in residual is isolated. P's residual moves from −0.2 to −9.2, and its square grows from 0.04 to 84.64, covering a large part of the quadrant. Total area rises to 86.2, with 98% coming from P alone.

**The re-solve** (beat 12). The same two formulas run on the updated points. x̄ stays at 0, ȳ drops to −1, and Sxy falls from 48 to 12, shifting the line to ŷ = 0.2x − 1. The method is unchanged, yet the new line pulls away from the eight fixed points.

**The trade** (beat 13). The meter updates the second bar with the new costs. The eight pinned points now pay 21.96 together instead of 1.56, while P drops from 84.64 to 33.64, giving a total of 55.6, the exact minimum for this dataset. Across the nine points, six fit worse, one is unchanged, and two (including P) fit better, separating the least-squares optimum from the line that best tracks the majority.

**Close** (beat 14). After computing the means, two centered sums and one subtraction found the optimal line without iteration, and squaring the residuals allowed one outlier to steer it. When that sensitivity does not match the problem, change the loss function rather than the solver. Gradient descent, covered in the next lesson on a one-parameter bowl, reaches a minimum by stepping downhill instead of solving in closed form.

Three recipes vary one condition each. **Eyeball it** sets the candidate line to ŷ = x, which looks close to the points yet still has 2.5× the optimal squared area. **Wrong anchor** sets ŷ = 3, missing the mean point, so beat 7 flags the offset and the swing must translate as well as rotate. **Data that bends** loads seven points on y = x² − 3, where symmetry makes Sxy equal to 0: the best line is flat at ȳ = 1 with MSE 12, and the final beat confirms that no (m, c) scores lower because a straight line cannot bend to match a parabola.

## Time and Space Complexity

Two passes over n points (one for the means, one for the sums) take O(n) time and O(1) extra space for a few running totals. A single-pass version accumulating Σx, Σy, Σxy, and Σx² yields the same mathematical result with worse numerical conditioning. With d features instead of one, the closed-form normal equations become (XᵀX)⁻¹Xᵀy at O(n·d² + d³) cost. Iterative methods replace the closed form when d is large because factoring or inverting a d × d matrix becomes expensive. Even when d is small, numerically stable code passes X and y to a QR- or SVD-based least-squares solver instead of computing an explicit inverse, avoiding the condition-number squaring caused by forming XᵀX.

## Edge Cases

- **Every x identical.** Then Sxx = 0 and the slope is 0/0. Geometrically the data is a vertical stripe and no non-vertical line is preferred; algebraically the model is unidentifiable. This lesson's eight pinned points already span x, so no setting of P can reach it, but any real implementation needs the guard.
- **Zero covariance.** In the *Data that bends* preset, Sxy = 0 forces m = 0, so the fit collapses to the horizontal baseline ŷ = ȳ with large residuals. A zero slope means x has no linear relationship with y, even though y = x² − 3 determines y from x.
- **A steep guess line.** Set m = 3, c = 4 and the candidate crosses the visible square in one short stretch, leaving through the top and bottom edges, so most of its predictions land off the plot. The status panel and the meter still price every one of them accurately.
- **Duplicate x values.** Moving P onto an x already occupied by another point is valid; the fit requires only that the x values are not all equal.
- **A point exactly on the line.** Its residual is 0, its square has zero area, and it contributes nothing to the total. It still contributes to the means and to Sxy, so it is not the same as deleting it.

## Common Mistakes

- **Measuring perpendicular distance.** Ordinary least squares minimizes vertical residuals. Minimizing perpendicular distance is a different method (total least squares, closely related to PCA) that treats x and y symmetrically and generally yields a different line.
- **Believing the line has to be searched for.** Simple linear regression has a closed form. Running gradient descent on one feature iterates toward an answer you can compute directly in two passes; iterative optimization is needed for models without a closed-form solution.
- **Reading SSE and MSE as the same number.** SSE is the total squared area, while MSE is the average squared area per point. On this nine-point dataset they differ by a factor of nine, so reporting an error of 40 is ambiguous without stating which metric is meant.
- **Treating MSE alone as proof that a linear model fits.** MSE compares candidates only within the chosen model family. On the bending dataset, MSE bottoms out at 12 because no straight line can fit a parabola; that floor comes from the linear model class rather than from a fitting failure.
- **Blaming the fit for outlier sensitivity.** The tilted line that follows a moved outlier is the exact least-squares optimum for squared loss. If that sensitivity is undesirable, change the loss function rather than the solver.
- **Assuming shifting the data changes the slope.** Adding a constant to every y leaves m unchanged because Sxy and Sxx depend only on deviations from the means, which shift along with the data. Only the intercept c absorbs the vertical shift.
- **Confusing "passes through the mean point" with "passes through the origin".** The default dataset is centered, so here they coincide. Move P and (x̄, ȳ) moves with it; the line keeps following the mean and passes through the origin only when the fitted c happens to be 0.
