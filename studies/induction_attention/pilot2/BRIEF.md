# Theory agent's assessment of the stage 4a pilot (verbatim)

Received from the user on 2026-12-06 with the instruction "theory agent's assessment. continue". The text below is
unedited. The block quoted under "What I'd send the agent" is the task for pilot 2.

---

Yes. **The attention agent finished the pilot and stopped where the protocol told it to. I agree with that decision.** All 24 runs completed. The ordinary two-layer transformer learned selective copying in four runs, but none of its eight runs produced the checkpoint required for the prospective forecast. Stage 4b was therefore skipped. The separate TTN work continued after your linked commit. All five new seeds passed their initial checks and had their intervention targets recorded. [Attention pilot verdict](https://github.com/aniket-desh/coupled-tensor-networks/blob/c177782bd2872da6284b355ab73fe6bf05e6e834/studies/induction_attention/STATUS.md) · [Subsequent TTN commit](https://github.com/aniket-desh/coupled-tensor-networks/commit/81bbc046749a6c30f433bbe31d3cdf979293c3e0)

### What the pilot tells us

| Experiment | Result | Interpretation |
|---|---|---|
| Exact TTN-to-attention comparison | Reducing the initial selective-copy coefficient \(D_0\) tenfold delayed onset by **1.45054** time units in the TTN, **2.30259** in the factored shifted-key head, and essentially **zero** in the direct-score head. | This is the strongest positive result. The models started with identical predictions, and their parameterizations correctly predicted three different training outcomes in advance. |
| Ordinary two-layer attention | At standard initialization, **4/4** runs crossed \(D=0.05\). At smaller initialization, **0/4** crossed by \(t=10{,}000\). The grid used two seeds per setting. | The standard-init model acquired the behavior. The question is what governed its onset. |
| Timing of predecessor routing | In the four learning runs, the routing index was at most **0.62** while \(D\) was small and growing. It crossed the required **0.8** only **50–100 time units after** \(D\) crossed 0.05. | The pilot found no measured interval in which routing was already strong and selective copying was just beginning. |
| Retrospective forecast | In the learning two-layer runs, the fixed-gain law predicted **5.2–7.2 times** the actual remaining time to onset, using per-run medians. The shifted-key control at small initialization was much closer, at **1.11–1.44 times**. | Applying the original formula outside its assumed regime gives a substantial timing error. The held-out forecast and the causal copy-acceleration experiment remain open. |

The precommitted theory, raw-prompt gradient-descent comparison, and pilot measurements are in the [study write-up](https://github.com/aniket-desh/coupled-tensor-networks/blob/c177782bd2872da6284b355ab73fe6bf05e6e834/studies/induction_attention/README.md).

### What I’d fix before interpreting the transformer mechanism

**The routing probe confounds position with token type.** It changes the preceding **key** and compares the effect with changing an earlier **filler**. It also uses only the `(+,+)` member of each value-swap family. A layer that becomes more sensitive to key identities can raise this index even if its preference for the immediately preceding position barely changes. In seed 0 at learning rate 0.1, the index rose from **0.62 to 0.82** between \(t=1130\) and \(1320\), while mean attention to the predecessor moved from **0.177 to 0.187**. Those observables can legitimately differ. What the data establish is that **this routing index crossed late**. Whether predecessor information was already available to the matching head is still an excellent causal question. [Probe implementation](https://github.com/aniket-desh/coupled-tensor-networks/blob/c177782bd2872da6284b355ab73fe6bf05e6e834/studies/induction_attention/tf.py#L174) · [Seed 0 trajectory](https://github.com/aniket-desh/coupled-tensor-networks/blob/c177782bd2872da6284b355ab73fe6bf05e6e834/studies/induction_attention/pilot/results/pilot/attn2_s0_lr0.1_init1/log.jsonl)

**There’s also a small positional shortcut at exactly the scale where you want to start forecasting.** The sampler places the matching pair first, then samples the distractor uniformly from the remaining legal positions. Edge positions have eight legal partners and interior positions have seven, so the two roles are distinguishable from position alone. Enumerating the legal placements gives \(D=1/1200\approx0.00083\) for the squared-loss-optimal predictor that sees positions and values but ignores key identities. That is far below the \(0.05\) onset threshold, but close to the \(0.001\) floor used in the retrospective analysis. A fair coin choosing which of two placed sources matches the query removes the shortcut exactly in the population. [Sampler](https://github.com/aniket-desh/coupled-tensor-networks/blob/c177782bd2872da6284b355ab73fe6bf05e6e834/studies/induction_attention/tf.py#L50) · [Forecast analysis](https://github.com/aniket-desh/coupled-tensor-networks/blob/c177782bd2872da6284b355ab73fe6bf05e6e834/studies/induction_attention/pilot_posthoc.py#L56)

### What I’d send the agent

> Keep the original stage 4a verdict and leave its held-out seeds untouched. Continue the independent TTN experiments. For attention, open a new pilot around one question: **what makes selective copying grow roughly three times faster than the fixed-gain prediction in the ordinary two-layer model?**
>
> 1. Make the two source roles exchangeable. On evaluation, pair each layout with both query choices and all four value assignments. Verify that a key-blind positional copier has exactly zero \(D\) on this bank.
> 2. On pilot seeds, measure predecessor routing with token-type-matched perturbations. Then patch the layer-1 representation at the value position after changing its predecessor and measure the downstream change in \(D\). This tells us when predecessor information actually affects selective copying.
> 3. At checkpoints before onset, decompose the instantaneous growth by parameter group. Under gradient flow, each group contributes \(-\langle\nabla_b D,\nabla_b L\rangle\) to \(\dot D\). Report layer 1, final-layer Q/K, final-layer V/O, and embeddings/readout separately. Check that their sum predicts a small full-gradient update. This identifies where the missing growth comes from.
> 4. Use that result to choose **one** causal branch. For example, if layer 1 supplies much of the excess growth, clone the same early checkpoint, freeze layer 1 in one branch, and use identical training batches in both. Record the predicted change in growth before running the branches. If this yields a quantitative model, freeze the forecast rule and test onset on fresh seeds against a simple extrapolation of the recent log-slope of \(D\).

The result I’d aim for now is sharper than getting two curves to overlap: **from an early transformer checkpoint, predict which weights are accelerating induction, then predict how much later induction appears when you freeze those weights.** The exact bridge gives you a quantitative starting point. The pilot gives you a specific discrepancy worth explaining.
