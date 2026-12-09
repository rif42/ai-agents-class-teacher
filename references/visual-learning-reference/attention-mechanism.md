---
title: "Attention Mechanism"
description: "Self-attention and transformers"
source: https://vizlearn.app/ai/nlp/attention-mechanism
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Attention Mechanism

The **attention mechanism** is how a Transformer makes each token's vector depend on the tokens around it. Every token projects a Query, a Key, and a Value; scaled dot-product attention scores each Query against every Key, turns the scores into weights with a softmax, and blends the Values in those proportions to produce a context-aware vector per token.

Attention works like a soft lookup. A database lookup matches a query against keys and returns a single value. Attention runs the same query-key-value structure but returns a weighted mixture of all the values, with weights set by how well the query matches each key. *Bank* next to *river* refers to a riverbank; *bank* next to *savings* refers to a financial institution. The same initial `bank` vector produces a different mixture in each sentence because the available keys changed.

## How the Attention Mechanism Works

Start with a row of token vectors `X`. Three learned matrices give each token three roles in the lookup:

- **Query** (`q`): the question this token asks ("what am I looking for?").
- **Key** (`k`): the label this token shows ("what do I offer to match against?").
- **Value** (`v`): the content this token hands over if attended to.

For one token, attention runs three steps. **Score:** dot its Query with every Key (a larger `q·k` marks a stronger match under this projection), then divide by `√dₖ`, the square root of the key dimension, to counter dimension-driven variance growth and reduce the risk of softmax saturation. **Softmax:** convert the scores into positive weights summing to 1, so they read like an attention budget: spend 69% here, 14% there. **Blend:** sum every token's Value scaled by its weight to form the sublayer's context-aware output.

Run all three steps for every token at once and you get the matrix form `softmax(QKᵀ/√dₖ)V`. It splits into two parts: the attention matrix `W = softmax(QKᵀ/√dₖ)`, whose row *i* is token *i*'s budget across all keys, and the output `Z = WV`, whose row *i* is token *i*'s blended vector.

## Attention Step by Step

The default sentence is `by the river bank`, and the animation walks the lookup for **bank** in full. The vectors are 4-dimensional so you can read them as numbers, which makes `√dₖ = 2` a clean divisor.

1. **Tokens.** Four tokens enter, each as a 4-dimensional embedding vector.
2. **Project.** Every token computes its Query, Key, and Value. Bank's Query comes out as `[2.3, 2.3, 0, 0]`, set up in this example to respond to content words of either sense.
3. **Score each key.** Dot bank's Query with every Key and divide by 2. Against `by`: `0.92 / 2 = 0.46`. Against `the`: `0`. Against `river`: `4.6 / 2 = 2.3`, aligning closely with river's label. Against itself: `1.38 / 2 = 0.69`.
4. **Softmax.** The scores `[0.46, 0, 2.3, 0.69]` become the weights `[0.11, 0.07, 0.69, 0.14]` (rounded for display). Bank puts 69% of its budget on *river*, 14% on itself, and the rest on the function words.
5. **Blend.** Each Value is scaled by its weight and summed. River's Value dominates the mixture, placing bank's new vector near `[1.43, 0.06, 0.14, 0]`, strongly aligned with the geographic coordinate. The updated `bank` vector now carries context from `river`.
6. **Parallel.** The same three steps run for all four tokens at once, filling the 4×4 attention matrix with one budget row per token.

Switch the context to `at the savings bank` and the same `bank` embedding attends to *savings* instead, blending in the financial Value. Nothing about the word changed; the keys available to match against did. On the canvas, watch bank's matrix row fill left to right (scaled scores during the score sweep, heat after softmax), and note the thick violet arc marking the dominant attention target while the output remains a mixture of all Values.

## Why Attention Is a Soft Lookup

A hard argmax lookup is brittle in two ways that matter for learning. It picks one row and drops every near-match; and because discrete selection is discontinuous, ordinary derivatives do not flow back through the choice to train the Q/K scores (even though the selected Value itself can still receive gradients). Softmax fixes both at once: every Value contributes in proportion to its match, and scoring, normalizing, and blending are differentiable, so the model can learn what to ask for.

The **Normalization** selector lets you disable individual parts of the formula to see what each piece does:

- **Scaled** runs the standard scaled dot-product formula taught here.
- **No √dₖ** feeds raw dot products straight into softmax. In this example the scores double and the distribution sharpens toward a hard lookup, illustrating how large score scales can saturate softmax and shrink its Jacobian during training.
- **Uniform** ignores the scores and pins every weight to `1/4`. Every token gets the same plain average of all four Values: the sentence's content is still in the average, but query-specific selection disappears.

The cost of comparing every token against every other: for `n` tokens of per-head dimension `d`, forming the explicit score matrix takes `O(n²·d)` time and `O(n²)` storage, plus the Value blend. That quadratic growth in `n` is why long contexts are expensive and why so much Transformer engineering focuses on making attention cheaper.

## Edge Cases

- **A token attends to itself.** The diagonal is part of the lookup: bank keeps about 14% on itself here, which is normal.
- **Weights sum to 1 per row.** Softmax runs across the keys one query at a time, so each row sums to 1 (up to display rounding).
- **The matrix is not generally symmetric.** Each row is its own budget: in the Scaled run, `bank → river` and `river → bank` differ because their Queries and Keys differ. Forced Uniform is the symmetric exception, with every entry equal to `1/4`.
- **Attention is blind to word order.** Nothing in score → softmax → blend reads a token's index; shuffle the tokens along with their vectors and the outputs shuffle identically (permutation equivariance). Real Transformers typically inject order via additive positions, relative biases, or Q/K rotations.

## Common Mistakes

- **Treating Q, K, and V as one vector.** They come from three distinct projections of the same token, and a token's Query need not match its own Key best (here bank scores `0.69` on itself vs `2.3` on *river*).
- **Softmaxing the wrong axis.** Normalize across the keys so each query's row sums to 1. The wrong axis silently breaks the layer while still printing plausible numbers.
- **Dismissing `/√dₖ` as minor housekeeping, or assuming it eliminates saturation.** Its effect depends on score scale: it counters dimension-driven variance growth without guaranteeing unsaturated scores.
- **Reading the matrix backwards.** Row *i*, column *j* means token *i* (the query) attends to token *j* (the key), never the reverse.

## A Note on Simplification

This lesson runs the exact scaled dot-product formula on a toy head: 4 dimensions, a single head, hand-set embeddings and projections chosen so `bank → river` and `bank → savings` read cleanly on screen, and no training, positional mechanism, or mask. Production Transformers run wider model and per-head dimensions across many parallel heads and stacked layers, with learned projections, output projections, residual connections, positional mechanisms, and (in decoders) causal masks.

A few mathematical boundaries still apply:

- A large dot product reflects alignment under a given Q/K projection, not a semantic guarantee, and the named coordinates used here are teaching labels rather than universal dimensions in real embeddings.
- Dividing by `√dₖ` controls score variance under standard unit-scale assumptions; it reduces saturation risk without guaranteeing unsaturated scores, and dropping `√dₖ` does not unconditionally halt training.
- Unscaled dot-product attention is still a valid form of attention, and in a full Transformer the blended output passes through output projections and residual addition rather than directly overwriting the token vector.
