---
title: "Next-Token Prediction"
description: "From logits to the next token — the objective behind every language model."
source: https://vizlearn.app/ai/nlp/next-token-prediction
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Next-Token Prediction

**Next-token prediction** is how an autoregressive language model generates text: given a prefix of tokens, it outputs a probability distribution over its full vocabulary (50,257 entries for GPT-2), picks one token, appends it to the prefix, and runs another pass.

Given `The capital of France is`, GPT-2 does not output "Paris" directly. Under greedy decoding (always picking the highest-probability token), ` the` leads (with its leading space attached, printed as `·the` on screen) at `p = 0.0846`, while ` Paris` lands **fifth** at `p = 0.0322` behind ` now`, ` a`, and ` France`. Two thirds of the probability mass sits outside the eight bars that fit on screen. Fluent text comes from repeating the loop step after step, not from high certainty on one token.

## How Next-Token Prediction Works

One pass of the model ends in a single large matrix multiply followed by softmax.

The transformer stack reads the whole prefix and builds a representation at every position; next-token generation pulls out the vector at the last position: `h`, 768 numbers in GPT-2 small. Multiply `h` by the unembedding matrix `W_u` (`50,257 × 768`) to get one raw score, a **logit**, per vocabulary token. Softmax exponentiates and normalizes those scores into probabilities summing to 1. Subtracting the largest logit from every score (so the leader reads `+0.00`) leaves softmax unchanged: the shared factor `e^(−c)` cancels between each numerator and the denominator, so only score gaps matter.

There is no external lookup step here and no special branch for geography questions: just a matrix multiply scoring 50,257 candidates. After `The capital of France is`, the top candidates in this recorded pass happen to be grammatical continuations (` the`, ` a`, ` now`).

The same probability distribution serves two modes:

- **Score real text.** Take a sentence you already have. At each position, look up the probability the model gave the true next token, turn it into bits of surprise via `−log₂(p)`, and average across the sentence. Every halving of `p` adds 1 bit (`p = 1` costs 0 bits, `p = 0.5` costs 1 bit, `p = 0.25` costs 2 bits). Training minimizes this negative log-likelihood objective (a causal forward pass can score every position together). Here the browser displays fixed offline scores without updating weights.
- **Generate.** Run the same forward pass, pick the highest-probability token, append it to the prefix, and repeat. Now the model is reading its own output.

Those two modes differ in one place: teacher forcing feeds the real next token from the text, while greedy generation feeds `argmax(p)`. The weights, unembedding matrix, and softmax stay identical; only the source of the next token changes.

## Next-Token Prediction Step by Step

The default run scores `The capital of France is Paris.` and hands off to the model after five tokens. GPT-2 splits the sentence into seven tokens, not seven words: `The`, ` capital`, ` of`, ` France`, ` is`, ` Paris`, `.`.

**Act 1: one prediction, taken apart.** Feed the first five tokens into the model. It produces the 768-d vector `h`, multiplies by `W_uᵀ` to get 50,257 logits, and applies softmax. The chart displays eight candidates; here are the top five, with logits shifted so the leader sits at `+0.00`:

| rank | token | p | shifted logit |
| --- | --- | --- | --- |
| 1 | ` the` | 0.0846 | +0.00 |
| 2 | ` now` | 0.0479 | −0.57 |
| 3 | ` a` | 0.0462 | −0.61 |
| 4 | ` France` | 0.0324 | −0.96 |
| 5 | ` Paris` | 0.0322 | −0.96 |

Those eight bars hold `32.02%` of the probability mass. The other 50,249 tokens hold **67.98%**, the invisible bulk of the distribution, so the animation gives the tail its own meter instead of drawing it as a ninth bar. Full-distribution entropy `H` (the expected surprise averaged across all 50,257 candidates, distinct from the single-token surprise `−log₂(p)` of whichever word arrives) is `8.65` bits, matching a uniform draw across roughly 402 options (`2^8.65 ≈ 402`).

**Act 2: the training objective.** Next, score the real sentence one position at a time. The prefix grows by one token per step, and each true continuation is priced in bits:

| position | prefix ends at | real next token | p | rank | bits |
| --- | --- | --- | --- | --- | --- |
| 0 | `The` | ` capital` | 0.0001 | 1,412 | 13.08 |
| 1 | ` capital` | ` of` | 0.1642 | 1 | 2.61 |
| 2 | ` of` | ` France` | 0.0065 | 14 | 7.26 |
| 3 | ` France` | ` is` | 0.1216 | 2 | 3.04 |
| 4 | ` is` | ` Paris` | 0.0322 | 5 | 4.95 |
| 5 | ` Paris` | `.` | 0.2612 | 2 | 1.94 |

Position 0 shows the steepest cost. After a single `The`, the true continuation ` capital` ranks 1,412 and costs `13.08` bits. Training does not skip tokens ranked outside the top candidates: it scores the token that appeared and pushes weights to raise its probability. Averaged over all six positions, the sentence costs **5.4797 bits per token**, a perplexity of `44.62` (`2^5.4797`, the equivalent branching factor of guessing among ~45 equally likely choices).

**Act 3: the loop.** Keep only the first five tokens (`The capital of France is`), discard the rest, and let the model write 12 greedy steps on its own, appending each `argmax` back to the prefix:

> ` the capital of the French Republic, and the capital of the`

The continuation is grammatical, yet after 12 tokens it has not finished a sentence and has restarted the same noun phrase. Even so, it averages **1.9445 bits per token**. Steps 2 and 10 (` of` after ` the capital`) cost `0.11` and `0.09` bits because the model assigns high probability to that continuation.

**Act 4: the verdict.** Two averages sit on one axis: `5.48` bits per token for the human sentence, `1.94` for the model's continuation. Before reading the ratio as a greedy-decoding effect size, look at what those two averages do not share: different starting positions, different lengths, and different continuations. They summarize the two bit strips on screen, not a controlled experiment.

The controlled comparison is a single step already shown in Act 1. At the handoff, both the real text and the model read the exact same distribution: one prefix, one pass, one set of 50,257 probabilities. The real token ` Paris` costs **4.95 bits**; the greedy pick ` the` costs **3.56 bits**. Only the chooser changed, and nothing in the vocabulary could cost less than ` the` because `argmax` and "cheapest available token" mean the same thing.

That per-step inequality holds by arithmetic at every handoff. The `2.82×` average ratio does not: the human average includes position 0 (`13.08` bits after just `The`). Score only the positions after the handoff and the comparison narrows to `3.45` vs `1.94`. Report the same-distribution step comparison; treat cross-span ratios with skepticism.

Finally, look at the cost of always picking the cheapest token: steps 0–3 (` the capital of the`) return verbatim at steps 8–11, repeating the same four-token phrase inside a 12-token window even as the full prefix keeps growing.

## Why Greedy Output Has Lower Surprise Yet Still Repeats

Human text is full of choices a language model cannot predict from the prefix alone: which fact comes next, which place name, which of six synonyms. Those choices create the expensive positions (` France` at rank 14, ` capital` at rank 1,412). Real prose costs more bits because it carries information the model did not already know.

Greedy decoding removes those surprises. Every step picks `argmax`, which by definition minimizes `−log₂(p)` on the current distribution. Run twelve steps and you get twelve locally cheapest choices.

The gap between two *sequence averages* is a looser measure: it compares different spans over different trajectories, and a greedy continuation that drifts into a high-entropy region can still be costly. Neither version measures writing quality; perplexity on a model's own output describes the model-and-decoder loop, not whether the prose is good.

The `counting` preset makes that distinction clear. Switch to `1, 2, 3, 4, 5, 6` and hand off after three tokens: at the handoff, the real token and the greedy pick are identical (`,`, at `1.45` bits). There is zero greedy advantage at the handoff, yet the sequence average still reads `2.77×` cheaper, mostly because the opening positions of the prompt are harder than the continuation. Cross-span ratios describe two spans; the per-step inequality is the claim that holds.

Because greedy decoding always selects the local leader, it can repeat phrases it just generated. Sampling controls such as temperature, top-k, and top-p open up alternative tokens and belong to the Decoding Strategies lesson.

## Edge Cases

- **The real token falls off the chart.** Two of the six positions in the default sentence have their true token outside the top 8, one at rank 1,412. The animation gives them a dedicated card rather than dropping them; an 8-bar chart is only a viewport onto 50,257 entries.
- **High-confidence prefixes.** In `1, 2, 3, 4, 5, 6`, Position 9 (` 6`) reaches `p = 0.9096` and entropy drops to `0.98` bits. Confidence belongs to the prefix, not permanently to the model; this recorded run keeps counting, though longer runs are not guaranteed to stay on track.
- **Handing over at the end of the sentence.** When the prefix already includes the period, there is no "real next token" left to score; the model continues past the period and, in some recorded runs, echoes what it just read (reaching probabilities of `0.50–0.97` on repeated tokens in the default trace).
- **Fluent and wrong.** Try `Water boils at 100 degrees Celsius at sea level.` with handoff after three tokens. GPT-2 writes `"about 1,000 degrees Fahrenheit"`, which is grammatical and false (at sea level water boils near `212 °F`, or `100 °C`). The animation prints the correction beside it so the canvas never teaches a falsehood. Low surprise is not truth; nothing in next-token likelihood checks facts against the physical world.

## Common Mistakes

- **Thinking the model outputs a word.** It outputs 50,257 numbers. Which token appears depends on the decoding rule wrapped around it.
- **Reading a top-k bar chart as the whole distribution.** Here 8 bars cover `32.02%`; the remaining `67.98%` holds most of the uncertainty, which is why full-vocabulary entropy matters more than the bars.
- **Confusing rank with probability.** ` Paris` is rank 5 and ` the` is rank 1, yet their probability gap is only about `0.05`. Ranks hide gaps, and a different prefix shifts both probabilities and order.
- **Equating low perplexity with good writing.** Repetitive text can get low perplexity from the model that wrote it (though not every repetition does). Perplexity measures how predictable a given text is to a model, not whether the text is useful or true.
- **Assuming the model carries hidden memory between calls.** Each forward pass sees only the supplied prefix (or its cached representations). Deleting an earlier token changes that context, though later tokens in the prompt may still carry clues about it.

## A Note on Simplification

Every probability on screen comes from a real GPT-2 small (124M, 2019 untuned base model) forward pass exported offline; the browser runs no live inference or training. The canvas collapses 12 transformer blocks into a single slab (attention and the transformer block have their own lessons), plots 8 of 50,257 logits, uses pure greedy `argmax` (no temperature, top-k, top-p, or repetition penalty), and omits the KV cache (which reuses prior key/value vectors while still running one new-token forward pass per step). Surprise is shown in **bits** (`log₂`) so `perplexity = 2^(bits/token)`; the softmax and cross-entropy lesson uses **nats** (`1 nat = 1.4427 bits`).

Keep these analytical boundaries in mind:

- A single recorded top-k ranking shows what the model scored highest for that prefix, not why training produced those weights.
- Repeating a four-token phrase inside 12 generated steps shows local phrase repetition, not proof of an infinite deterministic state cycle (the full prefix keeps growing).
- Both model training and decoding affect repetition: larger models do not guarantee repetition disappears, and sampling methods (temperature, top-k, top-p) change token choices without guaranteeing repetition-free output.
- High probability on one continuation (such as ` of` at `0.11` bits) leaves non-zero probability on alternatives; it never makes other continuations impossible.
