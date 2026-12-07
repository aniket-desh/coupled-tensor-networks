# Context: the theory agent's answer on scaling the clone result (verbatim)

The user asked the theory agent: "when you say the "predict different futures from identical behavior" was achieed in
the "minimal TTN", is that a limitation, could we expand/generalize/widen the scope? is our current TTN results on very
small TTNs, can we scale up?" Its reply is below, unedited. `BRIEF.md` is the task that followed from it.

---

Yes. **“Minimal TTN” limits the scope of the exact onset forecast. Your experiments already show that much larger TTNs learn induction-like retrieval.** The open question is whether you can look at the weights of a large, trained tree and predict *when* it will acquire selective copying.

### How large are your existing results?

| Result | Model size | What you established |
|---|---:|---|
| **Identical behavior, different futures** | **3 cores, 10 trainable parameters**, 8 binary prompts | From an aligned checkpoint, three clones give the same output on every prompt. The reduced gradient-flow equations predict induction at **5.3, 10.2, and 19.0** time units. Training follows those forecasts. [Model](https://github.com/aniket-desh/coupled-tensor-networks/blob/c6f4950e/studies/induction_dynamics/model.py#L3) · [Clone experiment](https://github.com/aniket-desh/coupled-tensor-networks/blob/c6f4950e/studies/induction_dynamics/README.md) |
| **Predict which part of a trained tree responds** | **16 leaves, bond dimension 32, 471,552 parameters** | Across five fresh seeds, the gradient-based rule picked the block with the largest immediate response at **13/15 checkpoints**, out of 31 blocks. The copy pulse produced no meaningful advance in induction onset. This was a different intervention from making function-matched clones. [Follow-up results](https://github.com/aniket-desh/coupled-tensor-networks/blob/c6f4950e/studies/induction_dynamics/followup/README.md) |
| **Learn retrieval at scale** | **16 leaves, bond dimensions 16–128, up to 29.5 million parameters** | The width-64 tree already reached median retrieval KL **0.0041**; width 128 reached **0.0037**. These runs establish that the larger architecture learns the task. They did not test weight-based forecasts of induction time. [Width sweep](https://github.com/aniket-desh/coupled-tensor-networks/blob/c6f4950e/studies/lang/lang-induction/README.md) |

### Part of the clone result already generalizes exactly

Take **any internal bond** of the untied retrieval tree. Call the adjacent tensors \(A\) and \(B\). Make a clone by setting
\[
A_\gamma=\gamma A,\qquad B_\gamma=\gamma^{-1}B.
\]
The scalings cancel in the contraction. **Every logit for every possible sequence is identical**, whether the tree has 10 parameters or 29.5 million. This is ordinary tensor-network gauge freedom. [frontiersin.org](https://www.frontiersin.org/journals/applied-mathematics-and-statistics/articles/10.3389/fams.2022.806549/full?utm_source=chatgpt.com)

You can also predict exactly how the rescaling changes the **initial learning rate of induction**. Let \(D\) be your selective-copying score, \(L\) the training loss, and \(S_A=-\langle\nabla_A D,\nabla_A L\rangle\) the contribution of tensor \(A\) to \(\dot D\) at the original checkpoint. Define \(S_B\) analogously. Under ordinary Euclidean gradient flow, the chain rule gives
\[
\boxed{\dot D_\gamma(0)=\gamma^{-2}S_A+\gamma^2 S_B+S_{\rm rest}.}
\]
Both gradients with respect to \(A_\gamma\) acquire a factor of \(1/\gamma\), which explains the square. This prediction works at an arbitrary trained checkpoint and requires no alignment assumption. It even tells you **which direction of rescaling should help on a particular bond**. The same calculation can be made separately for unconditional copying \(C\).

The difficult part is **time to onset**. In the 10-parameter model, five scalar factors determine their own future derivatives, so you can integrate them all the way to threshold. In a dense trained tree, \(S_A\), \(S_B\), and the other blocks’ contributions evolve as training proceeds. Merely verifying the boxed equation at 29.5M parameters would demonstrate the chain rule at scale. **Predicting which clone learns selective copying first, by how much, and whether the advantage survives at matched training loss would extend the scientific result.**

### The scale-up I’d run

1. **Start with the existing 471,552-parameter tree.** Fork one pre-induction checkpoint into \(\gamma=\tfrac12,1,2\) clones on one preregistered bond. Resume all three with plain SGD and identical minibatches after verifying ordinary SGD crosses the chosen threshold. Add an orthogonal bond rotation as a control: it preserves both the function and Euclidean gradient geometry, so its trajectory should overlay the original up to numerical precision.
2. **Forecast two things separately.** Before training each held-out clone, commit its predicted initial \(\dot C,\dot D\) and its predicted induction crossing time. For the crossing forecast, specify how the few measured quantities are assumed to evolve. Compare against extrapolating the initial slope. Also plot **\(D\) at matched training loss**. A clone learning selective copying sooner *at the same loss* is stronger evidence than a clone simply moving faster on everything.
3. **Transfer the frozen forecasting rule to width 64.** That takes you to **3.71M parameters** on a task the architecture already solves reliably. Hold out seeds and keep the rule fixed across widths. Then vary **tree depth** separately. Your existing 16-to-128 sweep widens the bonds while keeping 16 leaves, so it answers a different scaling question. [Existing architectures and training setup](https://github.com/aniket-desh/coupled-tensor-networks/blob/c6f4950e/studies/lang/lang-induction/README.md#L94)

I’d prioritize **a successful 471K-to-3.71M forecast with no width-specific refit** over another 29.5M training curve. That would earn a much stronger sentence for the post: *“We constructed large retrieval trees that agreed on every input, then predicted from their weights which one would learn induction first and by how much.”*
