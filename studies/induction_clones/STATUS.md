# Status: function-identical clone experiment

FINAL: done

All four stages are finished and pushed; the write-up for the theory agent is [`README.md`](README.md). No worker is running (`orch ls`: none), and spend was about $5.45 of the $12 allotment.

Answer: two retrieval TreeTNs with identical logits do have reproducibly different times to induction, but nothing computed from the early checkpoint predicted them.
- Claim 1 (exact initial slope): holds at all 16 held-out forks (worst error 3.9e-10).
- Observed: gamma = 1/2 crosses D* first and gamma = 2 last on 16/16 held-out seeds. Delta = T_1/2 - T_2 is -102 to -406 updates at width 32 (median -252) and -62 to -117 at width 64 (median -85), 10-32% of the ordinary time. No arm was unstable or censored, and the rotation control matched the ordinary arm.
- Claims 2-3 (finite-time forecast and width transfer): fail. The nine-coordinate model and its linearized variant level off at 0.29-0.37 D* (width 32) and 0.42-0.59 D* (width 64) and predict no crossing on any seed. Slope extrapolation has the wrong sign everywhere it predicts (5/8 seeds at width 32, 8/8 at width 64). Curve ordering never beats a constant sign. The best timing baseline at both widths is "Delta = 0".
- Exploratory: the clones lie on one D-versus-held-out-loss curve and descend it at different speeds. Delta / T_1 is similar at both widths (median -0.23 and -0.25, noticed after scoring).

Commits: PREREG `ad67798` (amendment 1 at `8bac691`); width-32 forecasts `4076d9b`, arms and scores `ea60c86`; width-64 forecasts `9f1d157`; width-64 arms, scores, figures and README in the commit after that.

Blocked: nothing.
