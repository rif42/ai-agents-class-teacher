---
title: "Training Loop"
description: "Train a tiny net live in your browser — watch the boundary learn, thrash, underfit and overfit."
source: https://vizlearn.app/ai/neural-networks/training-loop
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Training Loop

The training loop is the procedure that turns a neural network from random weights into a working model: run the data forward, measure the loss, backpropagate the gradients, update every weight, repeat. Gradient-based neural-network training uses this cycle at many scales. The default two-input, four-hidden-unit model has 17 trainable parameters, including biases.

Training is like studying from a practice set while a sealed exam stays separate. The 40 filled points on the canvas are the practice set: the network evaluates its predictions on them every epoch and updates its weights. The 20 hollow points are held out and never enter the gradient updates, so their results help assess generalization. Because you repeatedly inspect them while choosing settings, they function as a validation set in this playground despite the UI label “test”; a final unbiased evaluation needs separate untouched data. Watching the training and held-out scores move together or diverge shows whether the live browser network is generalizing.

## How the Training Loop Works

The network has two inputs, one hidden layer of tanh neurons (you choose 0, 2, 4, or 8), and one sigmoid output that reads as a probability. One epoch executes one full trip around the loop:

1. **Forward.** Every training point flows through the network: `h = tanh(W1·x + b1)`, then `p = sigmoid(W2·h + b2)`, giving the predicted probability that the point belongs to the positive class. With no hidden layer this reduces to `p = sigmoid(w·x + b)`.
2. **Loss.** Binary cross-entropy scores every `p` against the true label, penalizing confident errors steeply while assigning low loss to confident correct predictions.
3. **Backward.** The chain rule (the bookkeeping from the Backpropagation lesson) computes each weight's gradient with respect to the loss.
4. **Update.** Every weight steps opposite its gradient, scaled by the learning rate η (the step from the Gradient Descent lesson).
5. **Score the held-out set.** The loop also evaluates loss and accuracy on the 20 held-out test points without contributing to the gradients.

The playground runs full-batch updates (all 40 training points per update), targeting about 160 epochs per wall-clock second at 1× playback (scaled by the speed setting; a busy device may manage fewer). The colored field behind the points displays the network's output across the plane: indigo for positive predictions, magenta for negative predictions, and white along the `p = 0.5` decision boundary. Every cell of that field runs the same forward pass used for the loss, keeping the plot exact. Data generation and initial weights are seeded with no shuffling, so Reset replays the identical experiment.

## The Training Loop Step by Step

The default run (**XOR · η = 0.3 · hidden = 4 · clean**) opens paused at epoch 0. Press Play to watch four tanh neurons solve XOR, which a single linear boundary cannot separate.

1. **Epoch 0.** Weights start random. The decision field is a faint wash, and both losses begin near `ln 2 ≈ 0.69`, the cross-entropy of a coin flip.
2. **Early epochs.** Both curves drop quickly. At first the decision field looks nearly linear because splitting the plane along a straight line gives the fastest initial reduction in loss.
3. **The carve.** The boundary then bends. The four hidden neurons combine into a curved frontier that assigns the ++ and −− quadrants to one class and the mixed quadrants to the other, a shape no single line can form.
4. **Auto-pause around epoch 878.** Both curves flatten near zero, and train and test accuracy reach 100%. The run stops once train loss has stayed below 0.02 for 200 consecutive epochs; this window is a visualization threshold so runs terminate rather than a principled stopping rule. Because the check runs once per rendered batch of epochs, the pause can land a few epochs past 878. Real training stops on iteration budgets or validation loss.

Training and held-out scores fall together throughout the default run. The three recipe buttons each demonstrate a failure mode: **Too hot** and **Too simple** change one setting on XOR, and **Overfit** switches to noisy circle data with 8 hidden neurons:

- **Too hot (η = 30):** The loss spikes and drops erratically, and the decision field flickers between near-solutions and poor fits. The loss does not explode to infinity here: the derivative with respect to the output logit (`p − y`) is bounded, though gradients with respect to all network parameters need not be. This seeded run shows thrashing rather than unbounded growth, unlike the quadratic bowl in Gradient Descent where too-large `η` diverges.
- **Too simple (no hidden layer):** Logistic regression on XOR. Both curves plateau near 0.69 and accuracy stalls far short of solving the dataset. Optimization works as expected; model capacity is the binding constraint, reproducing the classic 1969 single-layer XOR limitation.
- **Overfit (circle · noisy · 8 neurons):** Test loss bottoms out within the first few hundred epochs, then climbs to more than double its minimum while train loss keeps falling toward zero. Train accuracy reaches 100% while test accuracy stays below 80%, because the network fits the noise in the training labels rather than the underlying circle.

## Overfitting, Underfitting, and Reading the Loss Curves

The solid line tracks training loss and the dashed line tracks held-out loss. Gradient updates target the solid line, though an oversized step can still push it up. A falling dashed line indicates the network is absorbing generalizable structure, while a rising dashed line suggests it is fitting training-specific patterns or noise; because the held-out set is finite, the curve provides evidence rather than an exact detector of that instant.

Reading both curves together diagnoses a run. Both falling indicates learning. Both staying flat and high can indicate underfitting, as well as optimization or data problems (in the no-hidden XOR preset, the capacity limit is known). A falling solid curve paired with a rising dashed curve indicates overfitting: earlier weights generalized better, which is why real training monitors validation loss and stops early. Large oscillations in both curves point to an oversized learning rate.

This playground uses a 2-D dataset and plain full-batch gradient descent so every regime appears within seconds. Real training adds minibatches, adaptive optimizers such as Adam, and regularization, while keeping the same core cycle: forward pass, loss, backpropagation, weight update, and held-out evaluation.

## Edge Cases

- **Linear mode draws a literal line.** With no hidden layer, the `p = 0.5` frontier is `w·x + b = 0`, so the playground draws it as a straight line over the field, matching the boundary rotated in the perceptron lesson.
- **The spiral tests capacity step by step.** At the default `η = 0.3`, a linear model scores barely above chance on the spiral; 2 neurons strain, and 8 largely fit it. Adding neurons adds curvature capacity, though the optimizer still has to find it: at `η = 30`, 8 neurons fail to converge.
- **A slow run is not a stuck run.** On clean XOR at `η = 0.03`, both curves are still falling when the 4000-epoch cap lands; on noisy data the dashed curve can already be turning up. Distinguish a slow run from **Too simple** by checking the slope: steady decline versus a flat plateau.
- **Resuming versus restarting.** Pausing mid-run lets Play pick up where it stopped, whereas once a run ends (converged, capped, or thrashed), Play replays it from epoch 0. Any knob change also restarts from epoch 0 with the same seeds for an identical replay.

## Common Mistakes

- **Reading train loss as learning.** Falling train loss shows the optimizer is fitting the training set; falling test loss is the evidence of generalization.
- **Treating more neurons as monotonically better.** On the noisy circle at the default `η = 0.3`, 8 neurons do worse on held-out data than a smaller network because surplus capacity fits the label noise.
- **Expecting "too hot" to mean explosion.** In this seeded run, `η = 30` causes thrashing rather than overflow. A bounded derivative with respect to the output logit does not guarantee bounded gradients or parameters throughout a network; true divergence appears on unbounded objectives such as the quadratic bowl in Gradient Descent.
- **Reading the auto-pause as convergence theory.** Stopping after train loss stays below 0.02 for 200 epochs is a window chosen so runs end on screen, not a production stopping criterion.
