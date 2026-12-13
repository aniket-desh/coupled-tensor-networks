# word2vec as a tied two-layer linear net on text8: which (V, d) to show, and does the analogy appear in steps?

A small vocabulary gives the cleanest analogy, and analogy accuracy does not jump in step with the loss. At
V = 2000 and d = 50, queen is the nearest word to king − man + woman. The two gender offsets (woman − man and
queen − king) have a cosine of 0.42, the highest in the sweep, and accuracy is 50.2% on the 586 Google analogy
questions inside that vocabulary.

Larger vocabularies make the offsets less parallel. At V = 20000 and d = 300 the cosine falls to 0.21, although queen
still ranks first. Over training, the paper-scale runs (V = 10000, d = 200, three seeds) keep their analogy accuracy
near zero through the first, clearly separate loss steps. Accuracy then climbs steeply and smoothly between
t ≈ 0.05 and 0.1, while the loss is in the ramp where text8's closely spaced eigenvalues have merged the steps.
The hypothesis that accuracy rises in distinct jumps aligned with loss steps is not supported. The three seeds
overlap, so this is a clean negative rather than an inconclusive result.

![Final accuracy per run, and accuracy over training against the loss](sweep.pdf)

## Runs

The model, target and step rule are as in [EXPERIMENT.md](EXPERIMENT.md): full-batch gradient descent on
¼‖WWᵀ − M*‖², with window 5, σ = 1e-12, lr = 0.05/λ₁, and run until 1.5× mode d's switch-on time. These runs used
one A40, took about 20 minutes, and cost about $0.20 of the $3 budget.

| run | V | d | accuracy (questions) | queen rank | cos(woman−man, queen−king) | loss above rank-d floor |
|---|---|---|---|---|---|---|
| v1500_d20 | 1500 | 20 | 0.381 (402) | 1 | 0.41 | 0.025% |
| v2000_d50 | 2000 | 50 | 0.502 (586) | 1 | 0.42 | 0.018% |
| v5000_d50 | 5000 | 50 | 0.427 (2352) | 2 | 0.34 | 0.007% |
| v5000_d100 | 5000 | 100 | 0.497 (2352) | 2 | 0.36 | 0.013% |
| v10000_d100 | 10000 | 100 | 0.453 (5451) | 2 | 0.32 | 0.004% |
| v10000_d200 | 10000 | 200 | 0.454 (5451) | 1 | 0.29 | 0.008% |
| v10000_d200_s1 | 10000 | 200 | 0.448 (5451) | 2 | 0.28 | 0.008% |
| v10000_d200_s2 | 10000 | 200 | 0.456 (5451) | 2 | 0.28 | 0.009% |
| v20000_d200 | 20000 | 200 | 0.386 (9867) | 1 | 0.30 | 0.003% |
| v20000_d300 | 20000 | 300 | 0.383 (9867) | 1 | 0.21 | 0.004% |

The accuracies are over different question sets, because only questions whose four words are all in the
vocabulary count. So they compare runs at the same V, not across V.

Queen's rank is fragile: at V = 10000, d = 200 it is 1 for seed 0 and 2 for seeds 1 and 2, with "throne" first.
Rank 1 versus rank 2 is not a robust difference between settings. Accuracy at that setting varies by less than 1
point across seeds (0.448 to 0.456).

## Checks

- **Convergence:** every run ended within 0.03% of its rank-d loss floor, against a criterion of 0.5%.
- **Control v5000_d100:** it reproduces the CPU run behind the current slide. λ₁(M*) = 1083.0 on both, and the final
  loss is within 0.013% of the floor. The RNG stream differs, which moves queen from rank 5 on CPU to rank 2 here,
  another sign that the rank is fragile.
- **Control v1500_d20:** it matches the CPU smoke test. Queen is at rank 1, and accuracy is 0.381 against the CPU's
  0.356 on the same 402 questions. The difference is attributable to the seed.

## What this does and doesn't show

- **The step timing is one setting only.** It is measured at V = 10000, d = 200, window 5, a single init scale and
  full-batch gradient descent on the quartic surrogate. Real SGNS word2vec on minibatches might behave differently.
- **One early bump wasn't followed up.** Accuracy briefly reaches about 5% of its final value near t = 0.004, before
  the loss moves. One plausible cause is that the normalized embeddings are already dominated by the top growing
  modes; this wasn't checked.
- **The slide-run choice is the user's.** Following the fixed rules, the slide's figure is unchanged until then.
