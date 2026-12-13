---
name: w2v-text8-big
title: word2vec as a tied two-layer linear net on text8, swept over vocabulary and embedding size, for the talk slide
status: done
gpu: NVIDIA A40
count: 1
min_gpu_gb: 40
hours: 1.5
budget_usd: 3
disk_gb: 60
data:
secrets:
approved_utc: 2026-12-08T20:31:48Z
result: not-supported
finished_utc: 2026-12-08T20:53:44Z
writeup: slides/learning-dynamics/w2v-text8-big/README.md
---

# word2vec as a tied two-layer linear net on text8, swept over vocabulary and embedding size, for the talk slide

## Question

The "Word2Vec is a deep linear network" slide shows the man/woman/king/queen analogy and the loss staircase from one
CPU run (V = 5000 words, d = 100). In that run, queen is only the 5th-nearest word to king − man + woman, and the two
gender offsets have a cosine of 0.30. Which vocabulary size and embedding dimension give the cleanest analogy on
text8 while keeping a visible staircase? Does the analogy appear stepwise during training, as the rank-incrementing
picture of Karkada et al. (2025) suggests? The answer picks the run the slide is drawn from. It's worth doing now
because the GPU sweep takes minutes, whereas the larger settings take hours on the coordinator's 2 CPUs.

## Hypothesis

Analogy quality depends on (V, d) non-monotonically. A CPU smoke test at V = 1500, d = 20 already gave queen at rank 1
(cos 0.42, 35.6% on 402 Google analogy questions), so a larger vocabulary isn't automatically better for these common
words. We expect the Google analogy accuracy to rise in steps that line up with steps in the loss, and to be near zero
before the first few modes are learned. Evidence against: accuracy rising smoothly with no relation to the loss steps,
or every setting leaving queen outside the top 5.

## Method

The model is `slides/learning-dynamics/word2vec_text8.py`. It does full-batch gradient descent on
L(W) = ¼‖WWᵀ − M*‖²_F, with M*_ij = 2(P_ij − P_iP_j)/(P_ij + P_iP_j), following Karkada et al. 2025, Theorem 1, in
the constant-G setting. P_ij is the co-occurrence distribution of pairs within ±5 words among the V most frequent
text8 words, symmetrized. Other settings, fixed across all runs:

- **Init and seed:** W ~ N(0, σ²) with σ = 1e-12, float32, seed 0.
- **Step size:** lr = 0.05/λ₁(M*), well inside the stability limit of 1/λ₁.
- **Run length:** steps run to 1.5 times the switch-on time of mode d, log(λ_d/(σ²V))/(2λ_d), so every learnable
  mode converges.
- **Recorded:** about 2000 loss points per run, and about 200 readouts of Google analogy accuracy and of queen's rank
  for king − man + woman. Accuracy is over questions whose four words are in the vocabulary; the nearest word is found
  by cosine, excluding the three query words.

The runs, all at window 5:

| run | V | d | seed |
|---|---|---|---|
| v1500_d20 | 1500 | 20 | 0 |
| v2000_d50 | 2000 | 50 | 0 |
| v5000_d50 | 5000 | 50 | 0 |
| v5000_d100 (control) | 5000 | 100 | 0 |
| v10000_d100 | 10000 | 100 | 0 |
| v10000_d200 (paper scale) | 10000 | 200 | 0, 1, 2 |
| v20000_d200 | 20000 | 200 | 0 |
| v20000_d300 | 20000 | 300 | 0 |

## Inputs

- **text8:** the first 10⁸ bytes of English Wikipedia, cleaned, 17M tokens. Downloaded on the worker from
  http://mattmahoney.net/dc/text8.zip, about 31 MB.
- **Google analogy questions:** questions-words.txt, 19,544 questions, downloaded from
  https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt.

No tars come from the global volume.

## Commands

```bash
set -euo pipefail
mkdir -p "$EXP_DIR/data" "$EXP_DIR/results"
curl -sSL -o "$EXP_DIR/data/text8.zip" http://mattmahoney.net/dc/text8.zip
(cd "$EXP_DIR/data" && unzip -o -q text8.zip)
curl -sSL -o "$EXP_DIR/data/questions-words.txt" https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt
run() {  # name vocab dim seed
  echo "$1" > "${ORCH_PROGRESS:-/dev/null}"
  uv run python slides/learning-dynamics/word2vec_text8.py "$EXP_DIR/data/text8" --vocab "$2" --dim "$3" --seed "$4" \
    --lr auto --steps auto --analogies "$EXP_DIR/data/questions-words.txt" --device cuda \
    --out "$EXP_DIR/results/$1" 2>&1 | tee "$EXP_DIR/results/$1.log"
}
run v1500_d20 1500 20 0          # timing step: also the smallest run, compared with the CPU smoke test
run v5000_d100 5000 100 0        # control
run v2000_d50 2000 50 0
run v5000_d50 5000 50 0
run v10000_d100 10000 100 0
run v10000_d200 10000 200 0
run v10000_d200_s1 10000 200 1
run v10000_d200_s2 10000 200 2
run v20000_d200 20000 200 0
run v20000_d300 20000 300 0
rm -f "$EXP_DIR/data/text8" "$EXP_DIR/data/text8.zip"   # don't publish the corpus back
```

## Expected outputs

- **Per run, in `$EXP_DIR/results/<run>/`:** `w2v_run.npz` (up to about 15 MB, most of it the float16 embeddings at V = 20000, d = 300), `w2v_analogy.tex` and
  `w2v_window.tex`.
- **Per run, in `$EXP_DIR/results/<run>.log`:** the printed eigenvalues, lr, steps, final loss against the rank-d
  floor, the top-5 words for king − man + woman, the offset cosine and the analogy accuracy.

After the run, on the coordinator, these go in this folder:

- **`plot.py`:** reads only the results above and makes `sweep.pdf`, with final accuracy and queen rank against
  (V, d), and accuracy over time on top of the loss for the chosen run.
- **`README.md`:** the write-up.

The slide's files in `slides/learning-dynamics/figures/` are replaced from the chosen run only once the user has
picked it.

## Controls

- **v5000_d100 reproduces the CPU run.** That CPU run is the one behind the current slide, which ended 0.015% above its
  rank-100 floor, with queen at rank 5 and a cosine of 0.30. On the GPU, the same configuration with a different RNG
  stream must again end within 0.1% of its floor. Its eigenvalues of M* must match the CPU's (λ₁ = 1083.05) to 4
  significant figures, since M* doesn't depend on the RNG.
- **v1500_d20 reproduces the CPU smoke test:** queen at rank 1, accuracy 0.356 on 402 questions, give or take what
  the seed changes.
- **Every run must end within 0.5% of its rank-d loss floor.** Otherwise it hasn't converged and its analogy numbers
  aren't final.
- **Three seeds at v10000_d200** show how much the analogy readouts move with the init alone.

## Success and failure criteria

- **The run succeeds** if every configuration finishes, both controls pass, and every run reaches its loss floor
  within 0.5%.
- **The hypothesis is supported** if, in at least the paper-scale run, accuracy rises in two or more distinct jumps
  that line up within one step width with drops in the loss.
- **The hypothesis is not supported** if accuracy rises smoothly or out of step with the loss.
- **The result is inconclusive** if the jumps are smaller than the spread across the three seeds.
- **The run itself has failed** if a control fails (wrong M*, so a bug) or a run errors. Then stop and report.
- **Choosing the slide's run is the user's call.** We'll recommend the setting with the best queen rank and offset
  cosine among those whose loss still shows separate steps.

## Time and cost

The estimate comes from FLOP counts, not a measurement on an A40.

- **Cost of one step:** about 4·V²·d FLOPs, two V×V×d matmuls. At V = 20000, d = 300 that's 4.8e11 FLOPs, about
  25 ms on an A40 in fp32.
- **Number of steps:** about 15·log(λ_d/u₀)·λ₁/λ_d, roughly 10–20k steps for the largest runs. The smoke test at
  V = 1500 took 3833 steps.
- **Runtime:** under 10 minutes for the largest run, about 30 minutes for all ten. Setup (uv sync, torch
  download) adds about 10 minutes.
- **Memory:** peak GPU memory is about 3 V×V float32 matrices, 4.8 GB at V = 20000, with one process per GPU, so
  `min_gpu_gb: 40` is generous. CPU RAM is about 5 V×V float64 matrices during the co-occurrence step, 16 GB at
  V = 20000.
- **Cap and budget:** an A40 costs roughly $0.40/hr, so this should come to under $0.50. The 1.5-hour cap and $3
  budget leave room for a slow setup.
- **If the timing step is 1.5× over:** drop v20000_d300 first, then the two extra seeds.

## If something fails

- **Out of memory at V = 20000:** skip both V = 20000 runs, and note this.
- **A download fails:** retry up to 3 times. If text8 is still unavailable, stop: there's no substitute without
  asking.
- **A run errors:** keep the finished runs, since each one saves its own folder when it ends, then stop and report.
  Results of a run stopped partway are lost, which is fine because each run is short.
- **Time cap reached:** whatever finished is published.
- **Allowed without asking:** retries, and skipping the V = 20000 runs on OOM. Everything else waits for the user.

## Fixed rules

- The model, target, σ, lr rule, step rule and window are as above, the same for every run. Nothing is tuned per run.
- The convergence check (0.5% of the floor) and both controls are applied before any analogy number is reported.
- The slide's figure isn't changed until the user picks a run.

## Questions asked before launch

The user asked to rent a GPU (an A40) for the bigger run. The sweep over (V, d) was added after the CPU smoke test
showed that a smaller vocabulary already gives a clean analogy. To confirm with the user at approval: the sweep, the
budget, and committing `slides/learning-dynamics/`, which is untracked, so the worker gets the script.

## Review

skipped: a short sweep of an existing, CPU-tested script, made for a slide figure, with its controls built in.

## Amendments

None.

<!-- Each change made during the run, with the time and the reason, recorded and committed before acting on it. -->

## Outcome

- Run: all 10 configurations finished, both controls passed, every run within 0.03% of its loss floor (criterion 0.5%).
- Hypothesis (accuracy jumps aligned with loss steps): not supported; accuracy stays near zero through the first
  loss steps and then rises smoothly in the late ramp, identically across three seeds.
- Cleanest analogy: V = 2000, d = 50 (queen rank 1, offset cosine 0.42, accuracy 0.502 on 586 questions).
- Cost and runtime: about $0.20 and 20 minutes on one A40, against $3 and 1.5 h.
- Write-up: [README.md](README.md).
