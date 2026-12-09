---
title: "Naive Bayes"
description: "Classify by multiplying per-feature probabilities — naive, fast, surprisingly strong."
source: https://vizlearn.app/ai/classical-ml/naive-bayes
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Naive Bayes

Naive Bayes is a probabilistic classifier that scores a document by multiplying one probability per feature (the probability of seeing that word in each class) and returning the highest-scoring class. The model is called "naive" because it assumes words are independent given the class, even when they co-occur in practice. Training takes one counting pass; prediction takes one multiplication per word.

Think of each word as a juror voting independently, with a weight fixed during training: `now` favors spam by roughly 3.7 to 1 regardless of what else appears in the email. Because words never interact during scoring, Naive Bayes stays fast enough for production spam filters, and it also counts correlated or repeated words as separate pieces of evidence.

## How Naive Bayes Works

Bayes' rule states that the probability a document `d` belongs to class `c` is proportional to `P(c) · P(d | c)`. Estimating `P(d | c)` directly is infeasible because the number of distinct documents is far larger than any training corpus. Naive Bayes makes that term tractable by assuming each word is drawn independently given the class, factoring the likelihood into per-word probabilities:

`P(c | d) ∝ P(c) · P(w₁ | c) · P(w₂ | c) · … · P(wₙ | c)`

Every term can now be estimated by counting. `P(c)` is how often class `c` appears in the training set, and `P(w | c)` is how often word `w` appears among the tokens of class `c`. Both come from one pass over the training data, which makes the counting pass inexpensive relative to iterative training in many settings.

Two practical adjustments turn that formula into working code. First, **smoothing**. If a word never appeared in one class, its raw probability there is zero, and a single zero factor zeroes out the entire product regardless of every other word in the document. Laplace (or Lidstone) smoothing adds a pseudo-count `α` to every word in every class: `P(w | c) = (count(w, c) + α) / (total_c + α·|V|)`. Unseen word-class combinations receive a small nonzero probability instead of zero.

Second, **logs**. Long documents multiply many probabilities below 1 and can underflow; the length at which this happens depends on the probabilities and numeric precision. Real implementations add logarithms instead, `score(c) = log P(c) + Σ log P(w | c)`, and compare scores rather than raw probabilities. Because `log` is monotonic, the class ranking is identical.

The animation draws that log form directly. Its axis plots the odds of spam against ham on a **log scale**, turning multiplication into horizontal displacement: each word shifts the marker by a fixed distance in its own direction, regardless of where the marker sits, as long as both ends stay on the drawn axis.

## Naive Bayes Step by Step

The lesson trains on eight emails (three spam, five ham) and classifies `free money meeting now` with `α = 1`. The vocabulary has 23 distinct words; spam contributes 12 tokens in total, and ham contributes 20.

1. **The prior.** Before reading any word, 3 of the 8 training emails are spam, so the odds start at 3 : 5 (a factor of ×0.60 against spam) and the marker begins left of center. On a corpus that is 99% ham, every email starts at 99 : 1 against spam.
2. **`free`.** It appears 3 times among the spam tokens and once among the ham tokens (the eighth training email is `free coffee in the kitchen`). With smoothing, `P(free | spam) = (3 + 1) / (12 + 23) = 0.1143` and `P(free | ham) = (1 + 1) / (20 + 23) = 0.0465`. The ratio is **×2.46** toward spam, moving the running odds from 0.60 to 1.47 : 1. Because `free` appears in ham as well, it adds a finite weight rather than deciding the class on its own.
3. **`money`.** It appears once in spam and zero times in ham. With smoothing, `0.0571` against `0.0233` gives another **×2.46**, moving the odds to 3.62 : 1. Smoothing keeps the weight finite even though `money` never occurred in ham.
4. **`meeting`.** Zero uses in spam and two in ham give `0.0286` against `0.0698`, a factor of **×0.41**. Because the factor is below 1, the odds drop from 3.62 : 1 back to 1.48 : 1 and the marker moves left, showing that evidence pushes in both directions along the axis.
5. **`now`.** Twice in spam, never in ham: `0.0857` against `0.0233`, the strongest factor in the email at **×3.69**. The odds finish at **5.47 : 1**.
6. **The verdict.** `score(spam) = −12.02` beats `score(ham) = −13.72`, so the answer is spam. Converting the odds gives `P(spam | doc) = 0.8454`. Taking `argmax` depends only on the sign of the score difference, whereas the converted posterior probability can be overconfident, as the following contrast beats show.

## Why a Repeated Word Inflates the Confidence

After the verdict, the default run rewrites the email as `free money meeting now now now`, repeating the strongest word without adding new information, and scores it again.

Because the model treats tokens as independent given the class, each extra copy applies the same ×3.69 factor again. Two additional copies multiply the spam-to-ham odds by about 13.6: **5.47 : 1 becomes 74.28 : 1** (shown rounded as **74.3 : 1** on screen), and the posterior rises from 0.8454 to 0.9867, even though the second and third occurrences of `now` are perfectly correlated with the first.

The predicted label stays spam while the reported probability jumps sharply. The same independence assumption that makes `P(d | c)` estimable also causes every duplicate token to count as separate evidence. In the animation, the two extra `now` chips enter the document strip and the marker takes two more identical steps right, each the same length as the first.

The same effect extends past literal duplicates. Any correlated features (`free` and `offer`, a word and the bigram containing it, or the same term in the subject line and the body) are multiplied as if each were independent, pushing the posterior away from empirical frequencies. Correlated evidence can make the model posterior poorly calibrated, so both ranking quality and calibration require evaluation.

## Time and Space Complexity

| Phase | Time | Notes |
|---|---|---|
| Train | O(N · L) | One pass over N documents of average length L, incrementing counters |
| Predict | O(\|C\| · L) | One lookup and one addition per word per class |
| Space | O(\|C\| · \|V\|) | A count for every word in every class |

Prediction time does not depend on the size of the training set, only on the length of the document and the number of classes. That low per-message cost (one hash lookup per word per class) is why Naive Bayes remained common in production spam filtering even after higher-accuracy models appeared.

## Edge Cases

- **A word in neither class.** Out-of-vocabulary words are not features; the model drops them and leaves the odds unchanged. Typing `urgent invoice attached` into the panel discards every token, leaving only the prior (ham at 62.5%) with no evidence from the email itself.
- **`α = 0`.** Setting the slider to zero breaks the default email: `money` never occurred in ham (zeroing ham's product), and `meeting` never occurred in spam (zeroing spam's product), leaving `argmax` comparing `−∞` to `−∞` with a `0 / 0` posterior. This lesson returns no prediction on a `−∞` tie; naive implementations do not crash and instead return whichever class appears first in dictionary iteration order.
- **α too large.** At `α = 5`, each class absorbs 115 pseudo-counts against 12 and 20 real tokens, pulling the default email's odds from 5.47 : 1 down to 1.23 : 1. Large `α` values wash out the observed counts and push every feature toward a uniform distribution.
- **An exact tie.** This trace resolves a tie to `ham`, the alphabetically first class. Leaving the tie-break to dictionary order is a real (if rare) source of non-reproducible predictions.
- **A repeated word.** Multinomial Naive Bayes counts every token, so `now now now` votes three times. Scoring each distinct word once (binarized multinomial NB) would treat it identically to one `now`; Bernoulli Naive Bayes also scores presence, but it estimates and scores words differently, so its numbers are not the same.

## Common Mistakes

- **Reading the posterior as a confidence.** `P(spam | doc) = 0.99` from a Naive Bayes model does not mean 99 emails out of 100 like this one are spam. It reflects a product of factors computed under the independence assumption, which correlated features inflate without adding evidence. Neither useful ranking nor calibration is guaranteed; evaluate both on held-out data.
- **Smoothing the numerator but not the denominator.** `(count + α) / total_c` is not a valid probability distribution because it does not sum to 1 over the vocabulary. The denominator must also grow by `α·|V|`; otherwise per-class probabilities sum above 1 and the comparison tilts toward the class with fewer training tokens.
- **Adding unseen words as count-0 features.** Treating an unseen word as count 0 gives it `α / (total_c + α·|V|)` in each class. Because the numerators match while the denominators differ, every unknown word biases the score toward the class with fewer training tokens. Drop out-of-vocabulary tokens instead.
- **Multiplying raw probabilities in production.** It works on four-word tutorial examples and silently underflows to `0.0` on real emails, causing every class to tie at zero. Sum logs instead.
- **Assuming a low count means low weight.** `money` appears once in the training set and carries the same ×2.46 factor as `free`, which appears four times (three in spam, once in ham), because the ham occurrence lowers `free`'s ratio. Each word's weight depends on the ratio between classes rather than its total frequency.

## When to Reach for It

Naive Bayes works well as a first baseline for text classification: it trains in one pass, predicts in one lookup per word, and needs only a smoothing parameter in this lesson (along with preprocessing and modeling choices in practice). Switch to a different model or add calibration when the predicted probabilities themselves must be reliable.

| Situation | What to use |
|---|---|
| Longer documents where how often a word appears is signal | Multinomial NB (the model in this lesson) |
| Short text where repetition is noise: subject lines, chat messages, log entries | Presence features: binarized multinomial NB scores each distinct word once (handling repeated words like `now now now`); Bernoulli NB also scores presence and absence |
| Continuous features (measurements, sensor readings) | Gaussian NB: same independence assumption, using a normal density per feature instead of a count |
| You need the probability, not just the label | Keep NB as a score and calibrate it on held-out data (Platt scaling, isotonic regression) |
| Features are correlated by construction: n-grams, TF-IDF over overlapping vocabularies, the same field twice | Logistic regression: fits the weights jointly so a redundant feature can be discounted instead of counted twice |

The last row addresses the limitation shown above: because Naive Bayes estimates each feature independently, it cannot discount a redundant feature.

## A Note on Simplification

This lesson runs a real multinomial Naive Bayes model: every count, probability, and score on screen is computed from the eight emails rather than hardcoded. A deployed spam filter adds much more machinery around the algorithm: it tokenizes headers and URLs as well as body text, uses character n-grams so that `fr33` does not read as an unseen word, carries tens of thousands of features weighted with TF-IDF or feature selection, and retrains continuously against adversaries reading its outputs. The failure modes demonstrated here (zero probabilities, over-smoothing, and correlated features inflating confidence) occur in production systems as well, shown here at a scale you can check by hand.
