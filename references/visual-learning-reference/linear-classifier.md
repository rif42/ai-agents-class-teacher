---
title: "Linear Classifier"
description: "One dot-product scorer per class: scores, argmax, and the straight borders that carve the plane."
source: https://vizlearn.app/ai/classical-ml/linear-classifier
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Linear Classifier

A linear classifier gives every class its own row of weights and its own bias, scores an input once per class with s_k = w_k·x + b_k, and returns whichever score came out highest. The rows are stacked into a matrix W and the biases into a vector b, so the whole model is s = Wx + b followed by argmax.

For three classes, that computes three dot products, running the same dot-product operation once per class.

Linear scoring constrains the shape of the decision regions. Because each score is linear in x, two classes tie along a straight line in the nondegenerate case. Together, those tie lines partition the plane into straight-edged, convex regions: one per class, with no curves, holes, or disconnected islands. That geometric limit is easy to miss in matrix form and explains why a linear classifier fails on non-convex datasets.

## How the Scores Become a Decision

Read the score function one row at a time. Row w_A defines a direction: points along w_A score high for class A, points opposite it score low, and bias b_A adds a constant offset independent of direction. Evaluating all K rows produces K scores for the same input, and `argmax` selects the class with the largest score.

Notice what `argmax` leaves out. It does not measure distance to a cluster, check whether x resembles training data, or report calibrated confidence. A point in the far corner of the plane still receives a class, often with a large margin, because linear scores grow without bound along each row's direction. This model has no "none of the above" output; rejecting out-of-distribution inputs requires adding a separate rule beyond `argmax`.

## Why Every Border Is Straight

Class i beats class j exactly when s_i > s_j. Write both out and subtract:

    w_i·x + b_i  >  w_j·x + b_j
    (w_i − w_j)·x + (b_i − b_j)  >  0

The equality case, `(w_i − w_j)·x + (b_i − b_j) = 0`, defines a straight line with normal vector w_i − w_j whenever w_i − w_j is nonzero. The model does not store decision boundaries separately: each boundary is the tie set between two linear score functions, which is always linear.

With two classes, that full line is the decision boundary. With three classes, it is only a *candidate* boundary. A tie between i and j forms an active decision boundary only along the segment where neither loses to class k; once the line enters territory owned by k, both i and j lose on both sides of it. That is why the animation draws each tie line only where its pair holds the top two scores, and why K classes produce up to K(K−1)/2 border *segments* meeting at triple points where three scores tie.

The same boundary equation gives two separate geometric effects, each isolated in one of the lesson's experiments.

**Turning a row rotates its region.** Every border touching class i has normal vector w_i − w_j, so changing the direction of w_i rotates all of class i's borders together. The wedge pivots toward the new weight direction, reassigning points along the swept edges.

**Changing a bias slides the borders without turning them.** Adding a constant to b_i leaves the differences w_i − w_j unchanged and shifts only the constant term. Every border of class i slides *parallel* to itself, expanding or shrinking class i's region while keeping every edge angle fixed. With three classes, the wedge keeps its angles; with more classes, edges can appear or disappear as constraints start or stop binding, without any edge rotating. Bias changes how much space a class claims without changing edge angles. Because only differences between biases enter the boundary equation, adding the same constant to all K biases shifts every score equally and leaves all boundaries unchanged.

## Why a Linear Classifier Cannot Make Islands

Class k's region is the set `{x : s_k ≥ s_j for every j}`. Each inequality defines a half-plane, so the winning region is an intersection of half-planes, and any intersection of half-planes is convex. That convexity property sets the structural limit of every linear classifier.

In a convex region, whenever class C wins two points, it must also win every point on the line segment connecting them. An intersection of half-planes cannot contain a dent, a hole, or a separate second lobe.

Suppose class C occupies two clusters in opposite corners of the plane, with class A's points lying along the corridor between them. To classify both clusters as C, class C's region must include both corners; by convexity, it must also include the corridor between them, misclassifying the class A points inside it. No choice of W, b, or learning rate can avoid this error because the target shape is not convex.

This is the multi-class version of the XOR limit for a perceptron, and it motivates multi-layer networks. Hidden layers transform the input coordinates until the classes become separable by convex regions, allowing a final linear layer of this exact form to classify them.

## Where W Comes From

In this lesson, W and b are fixed inputs chosen by hand so the geometry stays clear, and you can edit class C's row directly to see what each parameter controls. Production models instead learn W and b by measuring score errors and updating weights repeatedly through gradient descent and backpropagation. A common training setup converts scores into probabilities with softmax and minimizes cross-entropy loss, while alternatives such as hinge loss operate directly on raw scores.

Seeing how a fixed (W, b) partitions the plane clarifies what training adjusts: every weight update moves or rotates these linear boundaries.

## Linear Classifier Step by Step

The default run uses nine labeled points in three clusters, the query x = (−1, −4), and the hand-designed rows

    w_A = (1, −1), b_A = 0     w_B = (0, 2), b_B = 0     w_C = (−2, 0), b_C = 0

with all three biases at zero, so every pairwise boundary passes through the origin.

**Setup** (beats 1–2). Nine labeled points appear in their class colors (A at bottom right, B at top, C at left) along with the query x, drawn hollow before classification. Three weight vectors extend from the origin, one per row of W, each pointing into its corresponding cluster.

**Scoring** (beats 3–5). The model evaluates three dot products. For class A, s_A = 1×(−1) + (−1)×(−4) + 0 = 3; a dashed perpendicular drops from x onto w_A's line, showing the projection behind that score. For class B, s_B = 0×(−1) + 2×(−4) + 0 = −8, because x points nearly opposite w_B and projects behind the origin. For class C, s_C = (−2)×(−1) + 0×(−4) + 0 = 2. Each score appears on the left-hand scoreboard as a signed bar.

**The decision** (beat 6). From scores (3, −8, 2), `argmax` selects class A because s_A = 3 is highest, and x takes class A's color. Class A leads class C by a margin of 1, while class B trails by 11.

**The border** (beat 7). The verdict between A and C flips where their scores tie: (w_A − w_C)·x + (b_A − b_C) = 0, which simplifies to (3, −1)·x = 0, or x₂ = 3x₁. That line appears on the plane, with x sitting just on class A's side, matching the margin of 1.

**Building one region** (beat 8). Class C wins outright only where both inequalities hold, and the animation tints them one at a time. First, s_C ≥ s_A fills one side of x₂ = 3x₁ across the full plane. Second, s_C ≥ s_B fills one side of x₁ + x₂ = 0. Their overlap forms class C's region: `region(C) = {s_C ≥ s_A} ∩ {s_C ≥ s_B}`. Because every class region is built as an intersection of half-planes, every region is convex.

**The map** (beat 9). All three regions appear together with the third tie line, A against B along x₁ − 3x₂ = 0. Because all three biases are zero, all three lines meet at the origin in a triple point where all three scores tie. Each line is trimmed to the ray where its two classes hold the top two scores; past the triple point, a tie between A and B occurs inside class C's winning region. All nine labeled points fall in their own wedges, giving 0 errors of 9.

**What convex costs** (beat 10). A line segment connects two dots inside class C's wedge, and every point along the segment lies inside class C's region as well. That property follows directly from the half-plane intersection in beat 8. If class C tried to cover two separated clusters, its convex region would also have to cover the corridor between them.

**Experiment one: direction alone** (beats 11–12). Class C's row rotates a quarter turn from (−2, 0) to (0, −2) while keeping its norm and bias fixed, so every change comes from direction alone. As w_C rotates downward, class C's two borders rotate with it. Re-scoring the nine points yields 3 errors of 9: one of C's points now scores highest for B, two of A's points now score highest for C, and the query flips from A to C.

**Experiment two: bias alone** (beats 13–14). W returns to the original rows and only b_C changes from 0 to 3. The borders keep their exact angles and slide parallel to themselves, expanding class C's wedge. Re-scoring leaves all nine labeled points in their original classes (0 errors of 9) because none of the borders cross a training point, while the shifted border does cross x and flips the query from A to C.

**Close** (beat 15). The original parameters return with 0 errors of 9: one weight row and bias per class, one dot product per score, `argmax` over the scores, and straight, convex decision regions.

Switch the preset to **Two islands** and the same beats run over data no linear model can separate: class C occupies two opposite corners with class A's points strung along the segment between them, matching the arrangement beat 10 rules out. The map starts with 3 errors, rotating C raises the count to 4, biasing C raises it to 5, and an extra beat 15 draws the chord between the two islands before the close moves to beat 16. Any convex region holding both ends of that chord holds the whole segment, including the A points along it.

## Time and Space Complexity

Prediction computes one dot product per class, taking O(K·d) time for K classes and d features plus O(K) for `argmax`, with O(1) extra space beyond the K scores. Model storage is O(K·d) for the weight matrix (plus O(K) for biases). Because time and memory scale linearly in both K and d, linear layers remain the standard classification head at the end of deep networks, such as a 1000-class ImageNet classifier operating on learned features.

## Edge Cases

- **A tie.** The *On the border* preset places x at (−1, −3), giving s_A = s_C = 2. The point lies on the boundary with no strict winner; `argmax` returns A only because A comes first in class order. Any `argmax` implementation breaks ties by an arbitrary rule, so the geometric status is "on the border" rather than "class A."
- **A point far from everything.** The *Far corner* preset places x at (5, 5), giving s = (0, 10, −10) and predicting class B by a margin of 10 even though x is far from class B's cluster. A large linear score indicates distance along a row's direction rather than similarity to training data.
- **Non-convex data.** The *Two islands* preset fails structurally: sweeping every integer weight row for class C still misclassifies at least one point because the region must be convex while the data is not.
- **A zero row.** Setting w_k = (0, 0) gives class k the constant score b_k everywhere; it can still win wherever every competing score is lower. The input panel rejects zero weight rows.
- **Two identical rows.** If w_i = w_j and b_i = b_j, the two classes tie across the entire plane and no separating line exists. The panel rejects exact duplicates of class A's or B's row; giving class C the same weight vector with a *different* bias is allowed and shows the degenerate case where one class never wins and its region is empty.

## Common Mistakes

- **Thinking the model stores boundaries directly.** It stores weight rows and biases; borders are derived wherever two scores tie. That is why a K-class model has K rows and up to K(K−1)/2 borders rather than one boundary per class.
- **Using a single class's zero line as the border.** `w_A·x + b_A = 0` marks where class A's score turns negative, not where class A stops winning. Those two coincide in binary classification against a fixed zero reference, but with three classes only the difference between two rows gives the decision boundary.
- **Reading a score as a probability.** Scores are unbounded and unnormalized: values like 3 and −8 indicate rank order rather than probabilities. Softmax converts scores into probabilities as a separate monotone step, so it does not change any argmax verdict, move any border, or make boundaries curved.
- **Expecting bias to rotate borders.** Changing b_k cannot rotate a nondegenerate pairwise border; it translates class k's borders parallel to themselves, expanding or shrinking the wedge while keeping its angles fixed. Weight rows control border normals (though with more classes, changing a bias can also activate or deactivate edges of the polygon).
- **Blaming the optimizer for a convexity failure.** When classes are not linearly separable, longer training or a different learning rate cannot fix the error. Solving it requires a richer model class: engineered features, a kernel, or hidden layers.
- **Assuming argmax means the classes are separable.** Every point in the plane receives a predicted class, including regions far from any training data. A high-margin prediction does not imply that the input belongs near the training distribution.
