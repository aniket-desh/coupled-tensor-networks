# How learning to copy can help a network learn where to look

*Aniket Deshpande, on my work with Zach Furman during my Fall 2026 fellowship at the [Cambridge Boston Alignment Initiative](https://www.cbai.ai/) (CBAI).*

## TL;DR

- Can learning to copy a token help a network learn *which* token to copy? We've been studying this question in models where both operations use the same weights.
- In a ten-parameter tree tensor network, we can calculate the time between learning two orthogonal features. In one example, sharing a single weight cuts the gap between them from 99 units of training time to four.
- The same tree can learn a small part of an [induction circuit](https://arxiv.org/abs/2209.11895). The two features become *copy a token* and *prefer the token whose key matches the query*. They share the value projection.
- We can make three copies of the tree that agree on **every possible input** and predict, from their weights, which one will learn to distinguish the keys first.
- In two-layer transformers, removing an early copying gradient in the last head delayed selection in all 16 runs. At three and four layers the effect nearly disappeared. We got it back by intervening in several heads at once.

*Epistemic status.* The tree results are exact for the population gradient flow and initializations specified below. The transformer experiments are on synthetic retrieval tasks. We got the sign of an early intervention right and missed a quantitative forecast. The two-path model at the end is our attempt to explain the depth results. Its prediction that removing a useful gradient can sometimes *speed up* learning remains untested in transformers.

[Original experiments](https://github.com/aniket-desh/coupled-tensor-networks/tree/induction-followup/studies) · [The intervention](#5-three-networks-that-agree-on-every-input) · [Transformer results](#6-does-this-survive-in-a-transformer) · [Proofs and experimental details](#appendices)

## 1. How we got here

What could you learn about a network by looking at its weights if you already knew everything it would say?

Suppose I give you three checkpoints of networks learning a lookup task. Each sees a query, a key and a value. It should return the value if the key matches the query, and zero otherwise. Here's what they do so far.

| Prompt | Model 1 | Model 2 | Model 3 | Right answer |
|---|---:|---:|---:|---:|
| The key matches and the value is $`+1`$ | 0.5001 | 0.5001 | 0.5001 | 1 |
| The key differs and the value is $`+1`$ | 0.4999 | 0.4999 | 0.4999 | 0 |

For a negative value, just flip the signs. That's the entire task. You can evaluate the models exhaustively. You can even differentiate their outputs with respect to their inputs. You'll get the same answers.

Now we resume training. One of them reaches a fixed level of discrimination between the two rows in about a quarter of the time it takes another. I'd like to show you how to tell which one, before taking a single gradient step.

I came to this problem somewhat backwards. I spent part of October trying to get the features in a tree tensor network to learn independently. In November I was trying to find the smallest tree in which they couldn't.

I'd been reading about [alternating gradient flows](https://arxiv.org/abs/2506.06489). One of the questions I liked was what determines how long a feature can sit around doing almost nothing before it starts growing. In [deep linear networks](https://arxiv.org/abs/1312.6120), there's a particularly nice setting where you can solve for the growth of each singular mode separately. I wanted to know how much of that picture survived when the network branched.

The trouble was that I could make the calculation work by choosing an initialization that gave each feature its own set of weights. As Zach pointed out, that left us with very little of what was interesting about the tree. What would happen if we let the two features share just *one* of those weights?

![The shared tree’s first coefficient peaks at 1.017. Its second reaches half strength at time 85.77, compared with 197.86 for independent factors.](figures/01-coupling.png)

**Figure 1. Sharing one weight helps the tree learn the weaker feature earlier.** We integrated balanced gradient flow with targets $`(s_1,s_2)=(1,0.5)`$ and initial private weights $`\delta=0.01`$. **(a)** The stronger coefficient peaks 1.7% above its target (dashed line). **(b)** Dots mark the weaker feature’s halfway point, at time 85.77 with sharing and 197.86 without.

The left panel is what first got my attention. We're asking for a coefficient of one. The model gets to one, keeps going, and eventually comes back. At the instant it gets the answer exactly right, **what's still pushing it?**

It took me a little longer to appreciate the right panel.

## 2. The smallest tree I could find

A tree tensor network takes an input at each leaf, passes a vector up each branch, and combines the vectors where the branches meet. We'll do this once.

My first attempt had two input vectors and a scalar output. If the leaves apply matrices $`L`$ and $`B`$, and the root combines their outputs with a matrix $`R`$, the result is

```math
(Lx_L)^\top R(Bx_R)=x_L^\top (L^\top R B)x_R.
```

I'd gone to quite a bit of trouble to get back a matrix factorization. Under the input distribution we'll use, training the three matrices is precisely the familiar deep linear problem.

Here's the change that worked. Give the root an output index. Ask the left branch for **one number** and the right branch for two.

![The tree’s open output connects to a query in the second diagram. The left branch supplies a scalar value and the right branch supplies a two-dimensional key.](figures/02-architecture.png)

**Figure 2. The same ten weights implement one term of linear attention.** Colored nodes are trainable tensors. Numbers give index dimensions. **(a)** The orange branch sends one scalar to the root, whose upper leg is the output. **(b)** Contract that leg with $`x_q`$ and read the same weights as $`W_Q=R^\top`$, $`W_K=B`$ and $`W_V=u^\top`$. Both features use the orange value projection.

The tree on the left computes

```math
F(x_L,x_R)=(u^\top x_L)\,RBx_R.
```

Both inputs and the output live in $`\mathbb R^2`$. We have two parameters in $`u`$, four in $`B`$ and four in $`R`$.

What should we teach it? Pick orthonormal output directions $`e_1,e_2`$, orthonormal right features $`h_1,h_2`$ and a unit left feature $`g`$. My original teacher was the tensor

```math
T^\star=s_1 e_1\otimes g\otimes h_1
       +s_2 e_2\otimes g\otimes h_2.
```

Read the first term as “measure $`g`$ on the left and $`h_1`$ on the right, multiply the answers, and write the result in direction $`e_1`$ with strength $`s_1`$.” The second term writes in a perpendicular direction and looks for a perpendicular feature on the right. It asks **exactly the same question on the left**.

You could save four parameters by training $`P=RB`$ directly. You'd get the same class of functions. You'd also remove the part I wanted to study. If two tiny weights need to grow together before a feature becomes visible, how much can learning another feature help them along?

That's my qualification on “smallest.” I wanted two leaves, two distinct outputs, and two private factors per feature. There are cheaper ways to make two gradients interact.

## 3. How long does the second feature have to wait?

Train on independent inputs with identity second moments, using half the population mean squared error. Use the teacher's bases and initialize $`u=ag`$ with $`R`$ and $`B`$ diagonal. Their respective diagonal entries are $`r_i`$ and $`b_i`$. This alignment persists even if you train all ten entries separately ([Appendix A](#appendix-a-the-tree)).

The student's two coefficients are $`c_i=ar_i b_i`$. By orthogonality,

```math
\mathcal L=\tfrac12(s_1-c_1)^2+\tfrac12(s_2-c_2)^2.
```

You could read that loss and come away thinking we had two independent problems again. Try taking the gradient with respect to the weights. With $`E_i=s_i-c_i`$,

```math
\dot a=r_1b_1 E_1+r_2b_2 E_2,\qquad
\dot r_i=ab_iE_i,\qquad
\dot b_i=ar_iE_i.
```

Both errors get a vote on what happens to $`a`$.

Start with $`r_i=b_i\gt 0`$ and $`a=\sqrt{r_1^2+r_2^2}`$. These equalities are conserved, so $`a^3=c_1+c_2`$. That closes the whole calculation in two variables. Writing $`c=(c_1,c_2)^\top`$ and $`s=(s_1,s_2)^\top`$ gives

```math
\dot c=
\underbrace{\left(2a\,\operatorname{diag}(c)+\frac{cc^\top}{a^2}\right)}_{K(c)}(s-c).
```

The diagonal term comes from changing the private weights. The rank-one term comes from changing $`a`$.

Now look at the point on the left of Figure 1 where $`c_1`$ first reaches its target. At that instant,

```math
\dot c_1=\frac{c_1c_2}{a^2}(s_2-c_2)\gt 0
```

as long as $`0\lt c_2\lt s_2`$. The first feature has stopped asking for a change. The second is still training their common weight. The total loss can happily go down while the first feature gets worse.

### The bigger effect survives even if we stop moving the shared weight

Imagine freezing $`a`$ just after the first feature is learned. That removes the off-diagonal term. For the second feature, we still have

```math
\frac{d}{dt}\log r_2=a(s_2-c_2).
```

If $`a`$ started tiny and stayed tiny, this would be slow. But the first feature has already made $`a`$ large. While $`c_2`$ is small, its private weights now grow at an approximately constant *fractional* rate. It takes a logarithmic amount of time to make up a large multiplicative deficit.

Here's the precise statement for the unfrozen network. Fix $`s_1\gt s_2\gt 0`$, start both pairs of private weights at $`\delta`$, and let $`T_i`$ be the first time $`c_i=s_i/2`$. Compare with a network in which each feature has three independent factors, all initialized to $`\delta`$.

| As $`\delta\to0`$ | Time to the first feature | Gap $`T_2-T_1`$ |
|---|---:|---:|
| Independent | $`\Theta(1/\delta)`$ | $`\Theta(1/\delta)`$ |
| One shared factor | $`\Theta(1/\delta)`$ | $`\Theta(\log(1/\delta))`$ |

For $`s_1=1`$, $`s_2=0.5`$ and $`\delta=0.01`$, Figure 1's independent model reaches the two halfway points at $`99.15`$ and $`197.86`$. The shared model reaches them at $`81.99`$ and $`85.77`$. **The gap shrinks from 98.71 to 3.78.** Both models spend most of that first stretch waiting.

We balanced each architecture separately, which gives the shared model a factor of $`\sqrt 2`$ in its initial outputs. Matching those outputs instead leaves the asymptotic orders unchanged. [Appendix B](#appendix-b-the-gap-between-features) gives the proof.

I had started out looking for learning in stages. There's a funny implication here. The more useful the first stage is to the second, the harder it can be to tell there were two stages at all.

## 4. What's this got to do with induction?

In December, Logan Riggs Smith was looking for a change in activations around the point in training where a language model starts getting good at this sort of thing.

```math
\mathtt{A\ B\ \ldots\ A}\quad\longrightarrow\quad\mathtt B
```

One way a transformer can do this is to write information about the previous token at each position. At the final A, a later head can look for a position whose previous token was A and copy the token sitting there. This is the standard [induction head example](https://transformer-circuits.pub/2021/framework/index.html). [Singh et al.](https://proceedings.mlr.press/v235/singh24c.html) study how the pieces of such circuits come together during training.

After talking with Francesco Cagnetta, I tried a little experiment. How much does changing a B to a C change the model's preference for C over B at the end of each of these prompts?

| | Original | After the swap |
|---|---|---|
| Match | $`\mathtt{D\ E\ldots A\ B\ldots A}`$ | $`\mathtt{D\ E\ldots A\ C\ldots A}`$ |
| Control | $`\mathtt{A\ E\ldots D\ B\ldots A}`$ | $`\mathtt{A\ E\ldots D\ C\ldots A}`$ |

A model that likes repeating recent tokens might respond to both swaps. What I wanted was the *difference* between the responses. In an exploratory check on [Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m), I saw that difference grow sharply between checkpoints 512 and 1,000. That gave me a quantity to try to explain. I didn't know how to derive it for Pythia.

I did have a model lying around that took two inputs and produced a vector.

### What if we plugged the query into the output?

Look back at the right half of Figure 2. Feed the value $`x_v`$ to the left leaf and the key $`x_k`$ to the right. Take the dot product of the output with the query $`x_q`$. We get

```math
\begin{aligned}
f(x_q,x_k,x_v)
&=x_q^\top F(x_v,x_k)\\[2pt]
&=(u^\top x_v)(R^\top x_q)^\top(Bx_k)\\[2pt]
&=(W_Vx_v)\langle W_Qx_q,W_Kx_k\rangle .
\end{aligned}
```

So $`W_Q=R^\top`$, $`W_K=B`$, and $`W_V=u^\top`$. This is one source's contribution to unnormalized linear attention, with a scalar value. In the original teacher the same $`g`$ appeared in both terms. Now those terms share a **value projection**.

There are lots of ways of writing down something that looks like attention. The bit I like about this one is that we can keep the learning dynamics too.

Contract the student and teacher with the same independent query, with $`\mathbb E[x_qx_q^\top]=I`$. Conditional on the key and value, let $`d=F-F^\star`$ be the vector error. Then

```math
\mathbb E_{x_q}(x_q^\top d)^2
=d^\top\mathbb E[x_qx_q^\top]d=\|d\|^2.
```

The scalar and vector losses agree *at every setting of the ten weights*. Transposing the factors also preserves Euclidean distances. So the population gradients agree under the identification above, even away from the diagonal initialization. This particular argument ends when we introduce a softmax or let the query depend on the key.

### We just lost our reason for copying to come first

Take three independent fair signs $`q,k,v`$. In the bases from Section 2, with $`g`$ first on the value side, set

```math
x_q=(1,q)^\top,\qquad x_k=(1,k)^\top,\qquad x_v=(v,1)^\top.
```

All three have identity second moments. Contract the teacher with these inputs and you get

```math
f^\star=(s_1+s_2 qk)v.
```

My original teacher had strengths $`1`$ and $`0.5`$. On a mismatch, it would cheerfully copy half the value. To get the lookup rule we actually want, we need

```math
s_1=s_2=\tfrac12,\qquad
f^\star=\frac{1+qk}{2}v=\mathbf 1_{\{q=k\}}v.
```

Now the two features are equally strong. Initialize them symmetrically and they'll stay equal forever. We can't use the preceding gap theorem to explain an early copying phase here.

Let's give copying a head start by hand and see what it buys us. Write the aligned student's answer as

```math
f=Cv+Dqkv.
```

$`C`$ copies on every example. $`D`$ adds to the copy when the key matches and subtracts from it otherwise. Changing $`v`$ from $`-1`$ to $`+1`$ moves the output by $`2(C+D)`$ on a match and $`2(C-D)`$ on a mismatch. Subtract the two changes and you get **$`4D`$**. That's the binary version of the swap experiment.

Start the two private copy weights at $`0.05`$, the two matching weights at $`0.001`$, and balance the common weight as before.

![The wrong-key response peaks near 0.49. Removing the copy term from the shared weight’s update moves the selection halfway point from time 47.44 to 182.07.](figures/03-peak.png)

**Figure 3. Early copying helps the tree learn which key matches.** We initialized the private copy and matching weights at 0.05 and 0.001, respectively. **(a)** Under balanced gradient flow, the response per unit value is $`C+D`$ on a match and $`C-D`$ on a mismatch. The mismatch response peaks at 0.492 (dot). **(b)** Removing the copy term from the shared weight’s update shifts the first $`D=0.25`$ crossing from 47.44 to 182.07 (dots).

At time $`42.34`$ the model is passing through $`50.4\%`$ of a value it should copy and $`49.2\%`$ of one it should ignore. It's a surprisingly decent copier of the wrong thing.

We can say exactly when the wrong-key response peaks. Let $`M=C+D`$ be the matched response and $`W=C-D`$ the wrong one. For any balanced start with $`0\lt D\lt C`$ and $`M\lt 1/2`$, there's a unique peak in $`W`$. It occurs when

```math
M=\frac{3}{5+(W/M)^2}\in (0.5,0.6).
```

The bound is on the *correct* response at that instant. The height of the mistake depends on the initial asymmetry. [Appendix C](#appendix-c-copying-from-the-wrong-key) gives the full solution by quadrature.

For the right panel we change one line of the dynamics. The shared value weight normally follows

```math
\dot a=\underbrace{r_C b_C(1/2-C)}_{\text{copy}}
      +\underbrace{r_D b_D(1/2-D)}_{\text{selection}}.
```

Delete the first term for the whole run. Keep training both pairs of private weights. Selection still learns. It reaches $`D=0.25`$ at time **182.07** instead of **47.44**.

That answers one question about the role of copying. It also creates a problem. We've changed the function the model computes throughout training. Could we separate what the model has learned to *say* from how easy it will be to learn the next thing?

## 5. Three networks that agree on every input

Here's how I made the three checkpoints from the beginning of this post.

Start at $`C=0.5`$, $`D=10^{-4}`$ with balanced weights. Choose $`\gamma\gt 0`$ and make the replacement

```math
u\longleftarrow \gamma u,\qquad
R\longleftarrow R/\sqrt{\gamma},\qquad
B\longleftarrow B/\sqrt{\gamma}.
```

The factors cancel on every input. The models even agree on arbitrary real vectors outside the eight training prompts. Now resume ordinary gradient descent with the same learning rate.

![Three trees initially agree on every input. Increasing the value scale moves both the absolute and relative selection curves to the left.](figures/04-clones.png)

**Figure 4. Three trees agree on every input, yet learn at different speeds.** We multiplied the value weights by $`\gamma`$ and divided the query and key weights by $`\sqrt{\gamma}`$. Lines show full-batch gradient descent on all ten parameters and eight prompts. Open circles give the gradient-flow predictions for **(a)** $`D=0.25`$ and **(b)** $`D/C=0.5`$. With step size 0.001, all six timing errors were below 0.04%.

The right panel is the one I'd use to answer the opening question. If I just doubled the output of the network, I'd double $`D`$. I'd have made no progress at all on discriminating between keys. So look at the ratio

```math
\mathcal R=\frac{D}{C}=\frac{M-W}{M+W}.
```

At $`\mathcal R=1/2`$, the model passes a third as much of the wrong value as the right one. From the three identical starting functions we predict crossing times of **19.38, 10.33 and 5.33** for $`\gamma=1/2,1,2`$, respectively.

Where did the difference come from? With equal private factors within each path, subtract their log growth rates. The common $`\dot a/a`$ term drops out and we're left with

```math
\frac{d}{dt}\log\frac DC=2a(C-D).
```

Holding the function fixed, doubling the value weight doubles the initial rate of improvement in relative selectivity. There's a stronger result here. From a copy-fitted checkpoint $`C=1/2`$ and $`0\lt D\lt 1/2`$, increasing $`\gamma`$ strictly shortens the time to **every** relative threshold between the starting ratio and one.

The local derivative doesn't prove this. Each model goes on to have a different $`a`$, $`C`$ and $`D`$. The trick in [Appendix D](#appendix-d-ordering-the-clones) is to compare their speeds at the same *amount of selectivity*, however long it took each one to get there.

### Why I got fussy about the ratio

In a [larger sequence tree](https://github.com/aniket-desh/coupled-tensor-networks/blob/induction-followup/studies/induction_dynamics/followup/README.md), we tried taking a step to reward copying in a block picked for its ability to move the selection score. At **all 24 checkpoints**, the analogous selective logit contrast $`D`$ went up. At **all 24**, $`D/C`$ went down.

When we resumed training, almost all the apparent head start disappeared. On five new seeds the estimated mean change in crossing time was $`-1.2`$ updates, against a threshold of ten updates we'd picked in advance as meaningful.

This was a different edit in a different model. It was also a good way to fool yourself if you only measured the immediate change in $`D`$. From then on, the quantity I most wanted to see was what happened *after we let the model keep training*.

## 6. Does this survive in a transformer?

There's an embarrassing omission in the story so far. In $`\mathtt{A\ B\ldots A}`$, how did the tree know that the key associated with B was the token immediately to its left?

I gave it the key. The calculation explains how to learn to use a key once it's available. A sequence model also has to arrange for it to be available in the right place.

Let's fix this in two steps. First give the model more than one thing it could copy. Then make it work out where the key is.

### Measuring the same two things in any network

Take two sources with opposite binary keys. Exactly one matches the query. Call the associated sign $`v_m`$ and the other sign $`v_o`$. Summing the two tree outputs gives

```math
F=C\underbrace{(v_m+v_o)}_X+D\underbrace{(v_m-v_o)}_Z,
\qquad Y=v_m=\tfrac12 X+\tfrac12 Z.
```

This suggests a wonderfully lazy way of studying the problem. Just split the examples into two piles.

| Signs | What you can do without reading a key | What we measure |
|---|---|---|
| Agree, say $`(+,+)`$ | Return the common sign | $`C`$ |
| Conflict, say $`(+,-)`$ | Guess | $`D`$ |

With independent fair signs, $`XZ=0`$ on every prompt and $`\mathbb E[X^2]=\mathbb E[Z^2]=2`$. For *any* scalar predictor $`F`$, including a transformer with arbitrary internal computations, define

```math
C=\tfrac12\mathbb E[XF],\qquad D=\tfrac12\mathbb E[ZF].
```

Equivalently, take half the mean of $`YF`$ within each pile. Both scores are $`1/2`$ for a perfect predictor. A model that always returns the average sign has $`C=1/2`$ and $`D=0`$.

Now write $`F=CX+DZ+R_\perp`$. Orthogonality gives us a way to intervene,

```math
\tfrac12\mathbb E[(F-Y)^2]
=(C-\tfrac12)^2+(D-\tfrac12)^2
 +\tfrac12\mathbb E[R_\perp^2].
```

The first term contributes $`(1-2C)\nabla C`$ to the **descent direction**. We can calculate it on a balanced batch and remove just that contribution from the value and output matrices of an attention head. The rest of the loss can still train those matrices. In particular, we leave the gradient from the last term intact. That turns out to matter.

$`C`$ and $`D`$ tell us what a network does on average. Two networks with identical scores might read entirely different parts of the prompt. We learned this the hard way.

### A second way to get the right answer

In an [early two-layer experiment](https://github.com/aniket-desh/coupled-tensor-networks/blob/induction-followup/studies/induction_attention/README.md), we planned to wait for a checkpoint where the first layer already knew to look one token back and the second layer had barely started learning to select. We could then forecast the growth of selection while treating the first layer as approximately fixed.

In four pilot runs we never got such a checkpoint. By the time attention to the previous token was strong enough to pass our criterion, the model was already selecting. In [another check](https://github.com/aniket-desh/coupled-tensor-networks/blob/induction-followup/studies/induction_attention/copy_transfer/README.md), the later value position seemed to care much more about *which keys had appeared* than about *their order*.

So we built a task where we could tell two possible solutions apart. Here's a prompt, omitting two variably positioned blank tokens.

```math
(\mathtt{B\ C\ A}\; +)\qquad
(\mathtt{A\ C\ B}\; -)\qquad
\mathtt{A}\quad\longrightarrow\quad +
```

Return the sign immediately following the query letter. Each block contains the same three distinct letters. The last letter in each block is different, and the two earlier letters appear in random order.

Before reading on, cover up the last letter in each block. Can you still solve it?

```math
(\mathtt{B\ C}\; \square\; +)\qquad
(\mathtt{A\ C}\; \square\; -)\qquad
\mathtt{A}\quad\longrightarrow\quad {?}
```

A is missing from the first pair, so the answer must be $`+`$. I'll call that **exclusion**. The direct solution reads the letter next to the sign. The exclusion solution can get every example right while ignoring it.

Both fit inside a tiny softmax circuit. Let the first head at each sign attend only to the three letters in its block, with logits $`(r,0,0)`$ in nearest-first order. The difference in attention mass assigned to the query letter in the correct block versus the other one is

```math
\alpha(r)=\frac{e^r-1}{e^r+2}.
```

Let the second head score each block by $`2uw`$ times its mass on the query letter, then softmax over the two blocks and copy the signs with gain $`a`$. Its selective coefficient is

```math
D=\frac a2\tanh\!\big(uw\,\alpha(r)\big).
```

Positive $`r`$ and positive $`uw`$ work. So do two negatives. Pay less attention to the nearest letter, then choose the block containing *less* of the query.

In this constrained model, making the position trainable also changes the waiting time. Start at $`r=0`$ with $`u=w=\epsilon`$ and a positive gain. The first update to the position is of order $`\epsilon^2`$. With the initialization and mean-copy path in [Appendix E](#appendix-e-learning-a-position), reaching $`D=0.05`$ takes order $`1/\epsilon`$ time. With a useful positive position bias held fixed, the wait is only logarithmic in $`1/\epsilon`$.

### Which one does a transformer actually learn?

We trained two-layer causal transformers with one attention head and a GELU MLP per block. They could attend to any earlier token. We gave them no dedicated copy path and imposed no alignment between their weights. For each of 16 seeds we changed just one number, the first head's initial relative attention bias for the previous token. One model started at $`+0.5`$, the other at $`-0.5`$. Both were free to change it.

Every one of the 32 models got every conflict in the evaluation set right.

Take the original example. Make a second valid prompt by interchanging A and B throughout both blocks, keeping the signs and the final query fixed. The answer is now $`-`$. What would we have to transplant from that second prompt to make the first model change its mind?

The first head writes a sum of vectors at each sign position, one from each source token. Replace only the contribution from the adjacent letter at both signs with its counterpart from the donor prompt. Recompute the MLP and everything downstream. Then start over and replace only the contributions from the two farther letters.

![In all 16 paired seeds, only patching the two farther letters reverses the negative-bias models. Only patching the adjacent letter reverses the positive-bias models.](figures/05-patch.png)

**Figure 5. The initial position bias predicts which messages can flip the answer.** Columns pair two-layer transformers trained with the same seed. Rows give the distance from each sign to the patched source tokens. On conflicts, blue means the model favors the original answer and orange means it favors the donor’s. In all 16 pairs, the answer flips when we patch **(a)** the farther letters under negative bias or **(b)** the adjacent letter under positive bias.

The split was 16 out of 16 in both directions. We saw the same split when we kept the original attention probabilities and swapped just the contents of the messages. With zero initial bias, a separate input-swap test classified 13 runs as direct and three as exclusion.

This tells us quite a bit about which positions the networks use. I'd be more hesitant about saying they implement the softmax equations above. A patched activation can be something the network would never have produced on a real prompt.

### Can we stop copying from helping?

We took 16 new seeds and used the positive bias to encourage the direct solution. We trained each initialization three times on the same sequence of minibatches.

1. **Ordinary training.**
2. **Copy gradient removed.** For the first 25 updates, subtract the estimated copy contribution from descent in the last head's value and output matrices, before Adam.
3. **Control.** Change the gradient in those matrices by the same norm, in a direction orthogonal to the local gradients of both $`C`$ and $`D`$.

Then train normally. Record the first time $`D`$ reaches $`0.05`$, a tenth of its target. This measures the strength of a preference. Even a very small positive $`D`$ can get every conflict right in the idealized circuit.

![Copying recovers early in both conditions. For all 16 seeds the edit delays selection more than its matched control.](figures/06-timing.png)

**Figure 6. The two-layer models recover copying early but take longer to select.** **(a)** Median copying $`C`$ (dashed) and selection $`D`$ (solid) across 16 seeds. The gray strip marks the 25-update copy edit in the last head. Bands show the interquartile range of $`D`$ for ordinary and edited runs. **(b)** Each line pairs delays to $`D=0.05`$ relative to ordinary training, sorted by the edit’s delay. Median delays were 157 updates for the edit (circles) and 3.4 for the gradient-norm control (squares).

At step 25, median $`C`$ was $`0.402`$ in the ordinary networks and $`0.398`$ in the edited ones. I would have had a hard time guessing from those numbers what happened next.

**All 16 edited networks learned to select later.** The median delay was 157 updates. The control cost 3.4 updates. Restarting Adam for all three conditions at the end of the edit still left a median delay of 104 updates.

The intervention sometimes changed what the network went on to learn. At the end, one edited run was classified as exclusion and two were ambiguous. So even in two layers, it's risky to talk as though we'd slowed down the same computation in every network.

## 7. What did we get wrong?

### Could we forecast the delay for each seed?

Back in the tree, there was something quite satisfying about being able to write down 5.33 before running gradient descent. I wanted to see how much of that we could get away with in attention.

In a [separate, earlier experiment](https://github.com/aniket-desh/coupled-tensor-networks/blob/induction-followup/studies/induction_attention/copy_transfer/README.md) we trained two-layer attention-only models with SGD. The idea was to estimate how responsive selection would be to a change in the final head's query-key scores. Call that responsiveness the *matching gain*. Predict how much of it the copy edit would cost us, then use the deficit to predict the delay.

We fit three constants on ten development seeds and [committed the predictions](https://github.com/aniket-desh/coupled-tensor-networks/blob/induction-followup/studies/induction_post/README.md) for 20 new checkpoints before training their continuations. We also made a deliberately boring prediction. Guess the same delay, about 460 time units, for every model.

![One checkpoint predicted 234 time units of delay and took 939. Across 20 seeds the constant forecast has the lowest median absolute error.](figures/07-forecast.png)

**Figure 7. A constant forecast had the smallest median absolute error.** Each point represents one of 20 held-out seeds in two-layer attention-only models. Delay is the number of extra SGD updates to $`D=0.05`$ multiplied by the learning rate. **(a)** The diagonal marks perfect predictions and the horizontal line marks the constant forecast. The orange diamond is seed 207. **(b)** Black ticks mark median absolute errors of 227 for the checkpoint forecast, 120 for a replay developed afterward and 96 for the constant.

Look at seed 207. We predicted a delay of 234. It took 939. That was an unusually bad miss, but the aggregate result wasn't reassuring either. Selection was delayed in 20 out of 20 cases, and the **median absolute forecast error was 227, against 96 for the constant**.

Remember the unexplained part of the output, $`R_\perp`$? In the tree we could track the whole network with two numbers. In the transformer the same two numbers still gave us a perfectly good decomposition of the loss. Even when $`D`$ was tiny, errors in $`R_\perp`$ could change the weights we'd later rely on to grow $`D`$.

In a retrospective replay, updating a model using only the copy and selection terms predicted a median loss of about 5% of its matching gain. Keeping the residual term brought that estimate to 41%. We observed 43%. The resulting timing error fell to 120, still worse than the constant. And by then we were simulating a whole transformer to make the prediction.

### Maybe we could at least predict where to intervene

Here's a more local question. Suppose I make a small change in the last head to improve copying. Will the next step on its matching weights get me more selection than it would have before?

Call the last head's value and output parameters $`A`$ and its query and key parameters $`B`$. Define

```math
H=\|\nabla_B D\|^2,\qquad
J=\langle\nabla_A C,\nabla_A H\rangle.
```

$`H`$ is the first-order increase in $`D`$ per unit learning rate from a gradient ascent step on $`D`$ restricted to $`B`$. $`J`$ tells us how $`H`$ changes if we first take a step on $`C`$ in $`A`$. This is a new diagnostic. It uses a different derivative from the gain forecast above.

In the aligned tree, take $`A=a`$ and $`B=(r_D,b_D)`$. Then $`H=a^2(r_D^2+b_D^2)`$ and $`J=2CH/a^2\gt 0`$. In a transformer we can differentiate through the gradient to measure the same quantity.

![At every depth the edit reduces the gradient cosine. Only the two-layer models show a large median delay. An inset expands the three- and four-layer results.](figures/08-depth.png)

**Figure 8. The last-head edit lowers the gradient cosine at all depths. Only two layers show a large median delay.** **(a)** Cosine between $`\nabla_A C`$ and $`\nabla_A H`$ at update 25 during ordinary training (blue circles) and after the edit (orange triangles). **(b)** Paired delays to $`D=0.05`$ relative to ordinary training. The inset enlarges the deeper runs. Black ticks mark medians at each depth. The two-layer results reuse the 16 seeds from Figure 6. Each deeper model has eight new seeds.

Look at the four-layer runs. Every ordinary model has a positive cosine. Every edited one has a negative cosine. If I'd stopped there I would have been delighted.

On the right, the median delay from intervening in the last head goes from $`+157.3`$ updates to $`+5.6`$ to $`-5.1`$ as we add layers. Seven of the eight four-layer models actually cross *earlier* than their ordinary counterparts.

The derivative measures how a Euclidean step would change one head's sensitivity to matching. Adam takes a different step, and the rest of the network has no obligation to use that head. The tree has exactly one way to read out a value. What if we'd added another one?

### Did the useful head just move?

Leave the first layer alone so it can still write information about the keys. Split the remaining heads into the final head and the middle heads. In a three-layer model “middle” is layer two. In a four-layer model it's layers two and three together.

Remove the copy contribution for 25 updates in either group or both. Give each intervention its own control, matching the gradient perturbation norm in each affected head. That's seven runs per seed, counting ordinary training. In the next two plots, each point is **edit minus its own matched control**, so zero has a different meaning from Figure 8.

![Across eight seeds at each depth, editing both groups delays selection more than the sum of editing each group alone. The joint medians are 66.1 and 37.6 updates.](figures/09-joint.png)

**Figure 9. In all 16 seeds, the joint delay exceeds the sum of the separate delays.** For 25 updates we removed the copy gradient from the final head, the middle heads or both. Each line links one seed’s delays to $`D=0.05`$ against controls matched on gradient norm. Black ticks mark medians across eight seeds per depth. The joint edit added **(a)** 66.1 updates at three layers and **(b)** 37.6 at four.

If the relevant computation had just moved to the middle, we'd have expected the middle point to jump up. In three layers, the median delays were $`-3.3`$ updates in the final head, $`-1.0`$ in the middle, and **$`+66.1`$ in both**. In four layers, they were $`-0.8`$, $`-4.1`$ and **$`+37.6`$**.

For every seed at both depths, the joint delay exceeded the *sum* of the two individual delays. We computed this within each seed, before taking medians.

One possibility is that either group can make use of the early copy signal. But we had two more mundane problems. Adam can turn equal gradient norms into quite different step sizes. And the task still admits that exclusion trick.

### Making the control earn its keep

We measured the change in the actual Adam step caused by each perturbation. In the joint comparison the median control displacement was only 71% as large as the edit's at three layers and 73% at four. That's a substantial mismatch.

For a fresh batch we made two changes.

**First, randomize the two adjacent keys.** Flip a fair coin, sometimes exchange just those two letters, then recompute the answer. Now both of these occur equally often, conditional on what you can see if you cover the adjacent keys.

```math
\begin{aligned}
(\mathtt{B\ C\ A}\; +)\quad(\mathtt{A\ C\ B}\; -)\quad\mathtt A &\longrightarrow +\\[2pt]
(\mathtt{B\ C\ B}\; +)\quad(\mathtt{A\ C\ A}\; -)\quad\mathtt A &\longrightarrow -
\end{aligned}
```

The farther letters alone give you chance accuracy on conflicts.

**Second, match the size of the actual step change.** Measure how far the edited Adam step lands from where an ordinary step would have landed at those same weights. In each control head, take the ordinary step and add a displacement of that length in a direction orthogonal to the two score gradients.

![With randomized adjacent keys and controls matched on Adam step displacement, all 16 joint delays remain positive. The medians are 44.3 and 31.4 updates.](figures/10-challenge.png)

**Figure 10. The joint delay persists when the adjacent keys are randomized.** We repeated the 25-update edits from Figure 9, matching the size of the change in each head’s Adam step. Lines connect each seed’s delays to $`D=0.05`$ relative to its matched controls. Black ticks mark medians across eight fresh seeds per depth. The joint edit added **(a)** 44.3 updates at three layers and **(b)** 31.4 at four.

The joint effect still exceeded the sum of the individual effects in all 16 comparisons. The revised control matches the immediate displacement. The edited runs also change Adam's stored moments, which the control doesn't reproduce. We switched to this control after seeing partial results when an earlier attempt to match the steps failed. We reran all the conditions. I count this as exploratory evidence.

### Were we just making everything slower?

There's a comparison I wish I'd thought to make at the beginning.

In November the quantity I cared about was the time *between* learning two features. By December I'd ended up measuring when the second one arrived. We had enough information to go back and ask the original question.

Take the time when $`D`$ first reaches $`0.25`$ and subtract the time when $`C`$ first reaches $`0.25`$. Both are halfway to their targets. How much does the joint edit change that interval?

![All 32 segments rise from the matched control to the joint edit. The gap between half-copying and half-selection widens on both tasks at both depths.](figures/11-gaps.png)

**Figure 11. The joint edit widens the gap between copying and selection in all 32 pairs.** Each segment connects a control (square) to its edited run (circle) from Figures 9–10. We counted updates from $`C=0.25`$ to $`D=0.25`$. Black ticks mark group medians. At three and four layers, respectively, median paired increases were **(a)** 80.8 and 44.3 updates on the original task and **(b)** 44.0 and 26.1 with randomized keys.

On the randomized task, the joint edit delayed half-copy by about five or six updates. It delayed half-selection by about 49 and 32 updates. The median extra wait **between** the two was 44 updates at three layers and 26 at four.

That's the result I'd put next to Figure 1. The first figure says learning one feature can compress the gap in a system we can solve. The last one shows that taking away a particular early gradient opens the gap back up in these transformers. We still owe an explanation for what connects the two.

## 8. Where I'd go next

### Could removing a useful gradient actually help?

Some of the small negative delays in Figures 8–10 could easily be noise. I was curious whether we could get the sign to flip in a model with no noise whatsoever.

Give the little softmax circuit two parallel ways to select a value. Each has its own position bias, matching weights and value gain. A third path just copies the average of the two signs. Write

```math
F=b\frac X2+\sum_{i=1}^2 a_i\left(\frac X2+\theta_i\frac Z2\right),
\qquad \theta_i=\tanh\!\big(u_iw_i\alpha(r_i)\big).
```

At the start both position biases are zero. Both paths copy a little. Neither can tell the sources apart.

Now take away the contribution of copying to $`a_1`$ for the first four time units. Copying takes longer to fit, so the second path spends longer receiving updates from the copy error. **The spared path ends up with a larger value gain than either path would have had ordinarily.** If it's in a good position to learn matching, that can more than pay for the damage we did to the first path.

![In the two-path model, blocking the first path’s copy gradient raises the second path’s gain. The predicted time ratio falls below one near p = 0.836. Blocking both paths always delays selection over the plotted range.](figures/12-routes.png)

**Figure 12. Removing one copy gradient can speed up selection in the two-path model.** **(a)** Gains $`g_1`$ and $`g_2`$ after fitting copying alone, with the indicated gradients withheld for the first four time units. **(b)** Time to $`D=0.05`$ divided by ordinary training time, versus the second path’s relative initialization $`p`$. Lines give the small-initialization limit. Circles show numerical solutions for all nine weights at $`\epsilon=10^{-4}`$. The first-path edit (blue) crosses below one near $`p=0.836`$. Editing both paths (orange) always delays selection here.

Here's a quantitative prediction. Start $`a_1=a_2=1/4`$, $`b=r_1=r_2=0`$, with matching weights $`u_1=w_1=\epsilon`$ and $`u_2=w_2=p\epsilon`$. Write $`g_i`$ for the gains each path would reach if we held $`\theta_1=\theta_2=0`$, as in the left panel. For fixed $`0\lt p\leq1`$ and small $`\epsilon`$, the first time $`D`$ reaches $`0.05`$ satisfies

```math
T\sim\frac{3\pi}{\epsilon\max(g_1,p g_2)}.
```

At $`p=1`$, blocking the first copy gradient makes selection about **16% earlier**. Blocking both makes it **53% later**. But start the second path at $`p=0.7`$ and the same single edit makes selection **19% later**. [Appendix F](#appendix-f-two-paths) derives the crossover at $`p\simeq0.836`$.

The number 0.836 belongs to this toy circuit. We came up with the model after seeing the depth experiments. There's no reason yet to identify its two paths with two particular transformer layers.

### A test that would change my mind

I'd take the three-layer transformer on the randomized task and keep the edit in the last head fixed. Then I'd progressively weaken the initial ability of the middle head to learn a match. Scaling its query and key weights together is one place to start. I'd check how much that actually changes the response to a matching update, since rescaling them also changes attention entropy.

The two-path explanation makes three bets.

1. While we withhold the copy gradient from the last head, the middle head should receive *more* useful training from the remaining copy error.
2. As we weaken that alternative, the cost of editing the last head should increase. A reversal of sign would be especially informative.
3. If we can restore the missing gain while keeping current copying and selection roughly fixed, we should rescue some of the delay. A rescue that works just as well in an unrelated direction would make me suspicious.

I'd put the first and third checks alongside the timing plot. A nonlinear relation between total parameter displacement and learning time could also produce a large joint effect.

Zach and I spent a fair amount of time at CBAI talking about what learning theory and interpretability could do for each other. I think my favorite part of this project is the change in the question we were asking.

In October, I wanted to know when I could get away with solving for one feature at a time. By December, knowing the answer to that would have told me which part of the model to *avoid* simplifying away. The most informative experiment we had was to find the weight that two features both wanted to train and let only one of them train it.

And when that stopped working, we had a fairly concrete question to take back to the blackboard. Where did the other gradient go?

## Contributions and acknowledgements

I started with the shared-feature teacher, worked out its coupled dynamics, and developed the connection to induction during my CBAI fellowship with Zach Furman. Zach pushed me to keep the interaction between features in the model and to ask which parts of the calculation we could test in an attention network.

Thanks to Daniel Kunin for discussions about dormant features, Daniel Belkin for pointing out how changing the gradient metric can also produce overshoot in a linear network, and Logan Riggs Smith and Francesco Cagnetta for conversations that led to the conditional swap measurement. The observation in Pythia motivated the experiment. We haven't established this mechanism in Pythia.

The [fellowship studies](https://github.com/aniket-desh/coupled-tensor-networks/tree/induction-followup/studies) and [earlier writeup](https://github.com/aniket-desh/coupled-tensor-networks/tree/50171cc26fd5f06a5b0d3ef01937586366ba32d0/studies/induction_post/research) document the earlier work. The mismatch-peak calculation, additional numerical checks on the clones, derivative replays, depth experiments, gap analysis and two-path calculation are follow-ups developed while preparing the post. I used AI assistance for mathematical derivations, experimental code and runs, analysis, figures and drafting.

---

## Appendices

[Tree dynamics](#appendix-a-the-tree) · [Gap proof](#appendix-b-the-gap-between-features) · [Binary lookup](#appendix-c-copying-from-the-wrong-key) · [Clone comparison](#appendix-d-ordering-the-clones) · [Learned positions](#appendix-e-learning-a-position) · [Two paths](#appendix-f-two-paths) · [Experimental details](#appendix-g-experimental-details)

Throughout the derivations, dots denote continuous Euclidean gradient flow on separately trained scalar entries, with loss equal to half the population mean squared error. Equal initial factors can remain equal by symmetry. Tying them into one trainable scalar would change the metric.

### Appendix A. The tree

Work in the bases of Section 2. The student tensor has entries $`T_{oij}=u_iP_{oj}`$ with $`P=RB`$. The target slices are $`g_i S`$ for $`S=\operatorname{diag}(s_1,s_2)`$. Independence and identity second moments give

```math
\mathbb E[x_{L,i}x_{L,i'}x_{R,j}x_{R,j'}]
=\delta_{ii'}\delta_{jj'}.
```

Expanding the square therefore yields

```math
2\mathcal L=\|T-T^\star\|_F^2
=\|u\|^2\|P\|_F^2-2(u^\top g)\langle P,S\rangle_F+\|S\|_F^2.
```

Define $`G=(u^\top g)S-\|u\|^2P`$. The full negative gradients are

```math
\dot u=g\langle P,S\rangle_F-u\|P\|_F^2,\qquad
\dot R=GB^\top,\qquad \dot B=R^\top G.
```

At $`u=ag`$ with $`R,B`$ diagonal in the chosen bases, $`\dot u`$ is parallel to $`g`$ and both matrix derivatives are diagonal. Uniqueness of solutions gives invariance of this subspace. Substituting $`c_i=ar_ib_i`$ and $`E_i=s_i-c_i`$ recovers the scalar equations in Section 3.

Direct differentiation gives

```math
r_i\dot r_i=b_i\dot b_i=c_i E_i,\qquad
a\dot a=\sum_i c_i E_i .
```

Thus $`r_i^2-b_i^2`$ and $`a^2-\sum_i r_i^2`$ are conserved. For positive balanced starts, $`r_i=b_i`$ remains positive by $`\dot r_i=ar_i E_i`$. Also $`a\gt 0`$ and $`\sum_i c_i=a\sum_i r_i^2=a^3`$. The loss is nonincreasing, so it bounds the coefficients. Balance bounds the parameters and the solution extends for all $`t\ge0`$.

With equal private factors, whether or not $`a`$ is balanced,

```math
\dot c_i=\frac{\dot a}{a}c_i+2ac_i E_i
=2ac_i E_i+\frac{c_i}{a^2}\sum_j c_j E_j .
```

The second term couples the outputs. In particular $`\dot{\mathcal L}=-E^\top K E\le0`$, even during the overshoot. The calculation identifies the metric induced by these weights. It makes no claim that only trees can produce overshoot.

### Appendix B. The gap between features

**Claim.** For fixed $`s_1\gt s_2\gt 0`$, initialize $`r_i=b_i=\delta`$ and $`a=\sqrt 2\,\delta`$. Then $`T_1=\Theta(\delta^{-1})`$ and $`T_2-T_1=\Theta(\log(1/\delta))`$, where $`T_i`$ is the first half-target crossing. The constants may depend on the two strengths.

**Proof.** Put $`m_i=r_i^2`$, $`\rho=s_2/s_1`$ and change time by $`d\tau=a\,dt`$. Then

```math
\frac{d\log m_i}{d\tau}=2(s_i-c_i),\qquad
a^2=m_1+m_2,\qquad c_i=am_i .
```

Starting from equality, $`m_1\ge m_2`$ since at any equality the derivative of $`\log(m_1/m_2)`$ is $`2(s_1-s_2)\gt 0`$.

Stop at the first half-target event, whichever it is. Until then $`a`$ increases and $`d\log c_1/d\tau\ge s_1`$. The event must occur in finite time, since $`a\ge a(0)\gt 0`$. Moreover, up to that event,

```math
0\le\int_0^\tau c_2\,du\le\int_0^\tau c_1\,du
\le\frac{c_1(\tau)-c_1(0)}{s_1}\le\tfrac12.
```

Consequently $`m_i(\tau)=\delta^2\exp(2s_i\tau+O(1))`$ uniformly on this interval. At the stopping time $`\tau_\star`$ we have $`s_2/2\le c_1\le s_1/2`$ and $`c_1\le a^3\le2c_1`$. Thus $`a,m_1`$ are both of order one there, so

```math
\tau_\star=\frac{\log(1/\delta)}{s_1}+O(1),\qquad
m_2(\tau_\star)=\Theta\!\left(\delta^{2(1-\rho)}\right).
```

Since $`\rho\lt 1`$, $`c_2`$ still tends to zero. The first event must be $`T_1`$ for small enough $`\delta`$. Throughout this interval $`a`$ lies between positive constant multiples of $`\delta e^{s_1\tau}`$. Integrating $`dt=d\tau/a`$ gives $`T_1=\Theta(\delta^{-1})`$.

Up to $`T_2`$, the vector field at $`c_1=s_1/2`$ points toward larger $`c_1`$, since both errors there are positive. Thus $`a`$ stays bounded below, and the loss bounds it above, independently of $`\delta`$. Also

```math
s_2\le\frac{d\log m_2}{d\tau}\le2s_2.
```

Growing from $`\Theta(\delta^{2(1-\rho)})`$ to order one takes $`\Theta(\log(1/\delta))`$ in either time variable. This proves the claim.

For independent balanced triples the three equal weights of mode $`i`$ obey $`\dot x=x^2(s_i-x^3)`$. Thus

```math
T_i^{\rm ind}=\int_\delta^{(s_i/2)^{1/3}}\frac{dx}{x^2(s_i-x^3)}
=\frac1{s_i\delta}+O(1).
```

The remainder is bounded because subtracting $`1/(s_i x^2)`$ from the integrand leaves $`x/[s_i(s_i-x^3)]`$. The independent gap has leading coefficient $`1/s_2-1/s_1`$ multiplying $`1/\delta`$. Starting the independent factors at $`2^{1/6}\delta`$ matches the shared initial outputs and preserves the two orders. This proof requires a fixed strength gap.

### Appendix C. Copying from the wrong key

Set $`s_1=s_2=1/2`$ and impose full balance. Write $`M=C+D=a^3`$, $`W=C-D`$ and $`z=W/M`$. Adding and subtracting the two coefficient equations in Appendix A gives

```math
\begin{aligned}
\dot M&=\tfrac32 M^{4/3}\big[1-M(1+z^2)\big],\\[2pt]
\dot W&=\tfrac12 M^{1/3}W\big[3-M(5+z^2)\big],\\[2pt]
\dot z&=-M^{4/3}z(1-z^2).
\end{aligned}
```

If $`0\lt D_0\lt C_0`$ and $`M_0\lt 1/2`$, then $`0\lt z\lt 1`$ decreases. The curve $`1/(1+z^2)`$ moves upward. At contact $`\dot M=0`$, so $`M`$ stays below it and increases. Its positive lower bound forces $`z\to0`$, hence $`M\to1`$.

Let $`P=5M+W^2/M`$. It starts below three and tends to five. At any point with $`P=3`$, $`\dot W=0`$ and $`\dot P=(5-z^2)\dot M\gt 0`$. There is exactly one crossing, a maximum of $`W`$. There $`M=3/(5+z^2)`$ lies strictly between $`1/2`$ and $`3/5`$.

For the actual time, eliminating $`t`$ gives a linear equation,

```math
\frac{dM}{dz}-\frac{3(1+z^2)}{2z(1-z^2)}M
=-\frac{3}{2z(1-z^2)} .
```

The integrating factor $`\mu(z)=((1-z^2)/z)^{3/2}`$ yields

```math
\begin{aligned}
M(z)&=\frac{\mu(z_0)M_0+\tfrac32\int_z^{z_0}\sqrt{1-u^2}\,u^{-5/2}\,du}{\mu(z)},\\[2pt]
t(z)&=\int_z^{z_0}\frac{du}{M(u)^{4/3}u(1-u^2)} .
\end{aligned}
```

Recover $`D=M(1-z)/2`$, which is strictly increasing. For Figure 3, the peak is $`(t,M,W)=(42.33868,0.503830,0.492205)`$ and $`D=0.25`$ at $`47.43825`$.

Deleting the copy term in $`\dot a`$ replaces full balance with the invariant $`\kappa=a^2-r_D^2=r_C(0)^2`$. Now $`D=a(a^2-\kappa)`$ and $`\dot a=(a^2-\kappa)(1/2-D)`$. For $`D_0\lt d\lt 1/2`$, let $`a_d\gt \sqrt\kappa`$ solve $`a_d(a_d^2-\kappa)=d`$. Then

```math
T_{\rm edit}(d)=\int_{a_0}^{a_d}
\frac{du}{(u^2-\kappa)\big[1/2-u(u^2-\kappa)\big]}.
```

This gives $`182.06664`$ at $`d=0.25`$ with the same initial weights.

### Appendix D. Ordering the clones

Take equal target strengths $`s\gt 0`$, positive $`a`$ and equal positive private factors $`r_i=b_i`$ within each path. Suppose $`0\lt D\lt C`$ and

```math
z=\frac{C^2+D^2}{s(C+D)}\ge\frac34 .
```

Here $`z`$ is a new variable. The condition holds at $`C=s`$ for any $`0\lt D\lt s`$ since $`(1+t^2)/(1+t)\ge2\sqrt2-2`$ for $`t=D/s\in(0,1)`$.

**Claim.** After the rescaling in Section 5, the first time to any fixed $`\rho\in(D_0/C_0,1)`$ of the ratio $`D/C`$ strictly decreases with $`\gamma\gt 0`$.

**Proof.** Rescaling breaks the old balance relation. Keep track of its conserved difference $`h`$ and use a bounded version of selectivity as our clock. Put

```math
x=C+D,\qquad y=\frac{D}{x},\qquad
h=a^2-\frac{x}{a},\qquad m=\frac{x}{a^3}.
```

Let $`A(y)=(1-y)^2+y^2`$ and $`G(y)=y(1-y)(1-2y)`$. Substitution of the coefficient dynamics from Appendix A gives

```math
\dot a=\frac{x}{a}(s-Ax),\qquad
\dot x=xa(2+m)(s-Ax),\qquad
\dot y=2axG(y).
```

Since $`0\lt y\lt 1/2`$, $`y`$ increases. First we need to bound $`x`$ along each trajectory. We have $`z=Ax/s`$ and

```math
\frac{dz}{dy}=\frac{A'}{A}z+\frac{A(1+m/2)}{G}(1-z).
```

At $`z=3/4`$, use $`m\gt 0`$ to obtain

```math
4AG\frac{dz}{dy}\gt 3A'G+A^2=1-10v+28v^2\gt 0,\qquad v=y(1-y).
```

The quadratic has negative discriminant. Hence $`z\ge3/4`$ persists. It follows that $`x\ge3s/4`$, and the equation for $`\dot x`$ gives $`x\le\max(x_0,2s)`$. For fixed $`h`$, the identity $`x=a^3-ha`$ has a unique positive root in $`a`$ for $`x\gt 0`$, with $`dx/da=2a^2+x/a\gt 0`$ there. Thus $`a`$ stays bounded above and away from zero. Each threshold below $`y=1/2`$ is reached in finite time.

Now compare $`w=ax`$ at equal $`y`$. By the equations above,

```math
G(y)\frac{dw}{dy}
=\left(a+\frac{w}{a^3}\right)\left(s-\frac{Aw}{a}\right),
\qquad h=a^2-\frac{w}{a^2}.
```

Initially $`w_\gamma=\gamma w_0`$ and $`h_\gamma=\gamma^2 a_0^2-x_0/(\gamma a_0)`$ both increase strictly with $`\gamma`$. Suppose two clones with $`\gamma_2\gt \gamma_1`$ first met at a common $`y,w`$. We would have $`a_2\gt a_1`$, since $`h`$ is increasing in $`a`$ at fixed $`w`$.

At fixed $`y,w`$, the derivative of the right side with respect to $`a`$ is

```math
s\left[1+\frac{w}{a^4}(4z-3)\right]\gt 0.
```

Indeed $`z=Aw/(as)`$ decreases with $`a`$ and is still at least $`3/4`$ at $`a_2`$. Thus $`dw_2/dy\gt dw_1/dy`$ at the alleged first contact from above, a contradiction. Consequently $`w_2\gt w_1`$ throughout, and

```math
T_\rho=\int_{y_0}^{\rho/(1+\rho)}\frac{dy}{2w(y)G(y)}
```

is strictly shorter for clone two.

**Why the endpoint matters.** For $`C_0=s,D_0=d`$, the initial absolute growth rate after cloning obeys

```math
\left.\frac{d}{dt}\log D\right|_{t=0}
=(s-d)\left(\frac{d}{\gamma^2a_0^2}+2\gamma a_0\right).
```

This diverges for very small $`\gamma`$, even as the relative growth rate goes to zero. An absolute threshold just above $`d`$ can therefore give the opposite ordering. The [original eight-prompt experiment](https://github.com/aniket-desh/coupled-tensor-networks/blob/induction-followup/studies/induction_dynamics/README.md) and the additional relative crossings in Figure 4 agree for the chosen scales. Only the relative ordering has the theorem above.

### Appendix E. Learning a position

This and the next appendix use the original three-letter blocks, before the adjacent-key randomization. For each path $`i`$, the first softmax assigns the query letter mass $`e^{r_i}/(e^{r_i}+2)`$ at the matching block and $`1/(e^{r_i}+2)`$ at the other. The second softmax converts the resulting score difference $`2u_i w_i\alpha(r_i)`$ into a probability difference $`\theta_i=\tanh(u_iw_i\alpha(r_i))`$.

For one or two paths, include a scalar bypass $`b`$ that copies the mean sign. Using the unnormalized $`X,Z`$ from Section 6 throughout,

```math
C=\tfrac12\left(b+\sum_i a_i\right),\qquad
D=\tfrac12\sum_i a_i\theta_i,\qquad F=CX+DZ.
```

Since $`\mathbb E[X^2]=\mathbb E[Z^2]=2`$, the loss is $`e_C^2+e_D^2`$ with $`e_C=1/2-C`$ and $`e_D=1/2-D`$. This explains the factor of two relative to the one-source problem. Let $`\beta_i`$ be one except that we set it to zero on edited gains during $`0\le t\lt 4`$. Define $`H_i=e_D\theta_i`$ and $`A_i=a_i e_D(1-\theta_i^2)`$. The equations are

```math
\begin{aligned}
\dot b&=e_C, & \dot a_i&=\beta_i e_C+H_i,\\[2pt]
\dot u_i&=A_iw_i\alpha(r_i), & \dot w_i&=A_i u_i\alpha(r_i),\\[2pt]
\dot r_i&=A_i u_iw_i\alpha'(r_i), &
\alpha'(r)&=\frac{3e^r}{(e^r+2)^2}.
\end{aligned}
```

**One path.** Drop subscripts and take $`b=r=0`$, $`a=1/4`$, $`u=w=\epsilon\gt 0`$ initially. We prove that the first time $`D=0.05`$ obeys

```math
T=\frac{3\pi}{g\epsilon}-\frac{4}{3g}\log(1/\epsilon)+O(1).
```

Here $`g`$ is the asymptotic value of $`a`$ in the reference process that fits only copying, with $`\theta`$ held at zero. In that process $`\dot e_C=-(1+\beta)e_C/2`$, $`e_C(0)=3/8`$ and $`\dot a=\beta e_C`$. Hence $`g=5/8`$ for ordinary flow and $`g=1/4+(3/8)e^{-2}`$ for the four-unit edit. The leading delay ratio tends to $`2.078`$.

**Reduction.** The equality $`u=w`$ persists. For $`\lambda=u^2`$, division of $`\dot\lambda`$ by $`\dot r`$ eliminates $`A`$ and gives $`d\lambda/dr=2\alpha/\alpha'`$. Thus

```math
\lambda=\epsilon^2+J_0(r),\qquad
J_0(r)=\tfrac23\left(e^r-1+r+2(e^{-r}-1)\right).
```

Near zero $`J_0(r)=r^2-r^3/9+O(r^4)`$. This is where the reciprocal waiting time comes from. The position grows at a rate proportional to $`\epsilon^2+r^2`$.

**Controlling the approximation.** Write $`a_{\rm cp}`$ for the copy-only reference and $`\kappa=(1+\beta)/2`$. Solving $`\dot e_C=-\kappa e_C-H/2`$ and integrating the gain equation gives

```math
a(t)-a_{\rm cp}(t)=
\int_0^t H(s)\left[1-\frac12\int_s^t
\beta(v)\exp\!\left(-\int_s^v\kappa(w)\,dw\right)dv\right]ds.
```

The bracket lies in $`[1/2,1]`$ since $`\beta\le\kappa`$. Up to the threshold, as long as $`a\gt 0`$, $`r`$ increases and $`H\ge0`$. Hence $`a\ge a_{\rm cp}\ge1/4`$ by continuation. We have $`\theta=2D/a\le0.4`$, so $`A`$ is bounded below by a positive constant. Since $`J_0(r)\alpha(r)`$ diverges at large $`r`$, the position is bounded above before the crossing.

On this bounded interval $`J_0(r)\asymp r^2`$, $`\alpha'(r)`$ has a positive minimum and $`\alpha(r)=O(r)`$. Thus, with constants independent of small $`\epsilon`$,

```math
\dot r\gtrsim\lambda,\qquad H=O(\lambda r),\qquad
0\le a-a_{\rm cp}\le\int_0^t H(s)\,ds=O(r(t)^2).
```

The gain is bounded. The crossing is finite since $`\dot r\gtrsim\epsilon^2`$ and $`r`$ cannot diverge before it. Also $`r(T)`$ stays bounded away from zero since $`D=O(r)`$. Changing variables from $`t`$ to $`r`$ gives $`\int_0^T r^2dt=O(1)`$ and $`\int_0^T\theta\,dt=O(1)`$. The reference gain converges exponentially after the edit. Using $`2A=a(1-a\theta)(1-\theta^2)`$ now gives $`\int_0^T |2A-g|\,dt=O(1)`$, even though $`T`$ diverges.

Consequently

```math
gT=2\int_0^{r(T)}\frac{dx}{[\epsilon^2+J_0(x)]\alpha'(x)}+O(1).
```

**Evaluating the singular part.** Put $`B=\epsilon^2+x^2`$. Using $`\alpha'(x)=1/3+x/9+O(x^2)`$ at small $`x`$, the integrand including the factor two becomes

```math
\frac6B-\frac{4x}{3B}-\frac{2\epsilon^2 x}{3B^2}+O(1).
```

The remainder is uniformly bounded since $`x^2/B`$, $`x^4/B^2`$ and $`x^6/B^3`$ are bounded. Integrate to a small fixed positive cutoff below $`r(T)`$. The first term gives $`3\pi/\epsilon+O(1)`$, the second $`-(4/3)\log(1/\epsilon)+O(1)`$, and the third has bounded integral. The rest of the interval also contributes $`O(1)`$. This proves the expansion.

If instead $`r\gt 0`$ is held fixed from the start, $`\dot\lambda=2A\alpha(r)\lambda`$. The same gain bound from below holds, and $`\theta\le0.4`$ bounds $`\lambda`$ above. Also $`\int H\,dt=O(\int\lambda\,dt)=O(1)`$ by the lower bound on $`A`$. Hence $`a`$ and $`A`$ are bounded above, and the terminal $`\lambda`$ is bounded away from zero. Growing from $`\epsilon^2`$ to that level takes $`\Theta(\log(1/\epsilon))`$.

### Appendix F. Two paths

Both paths now contribute to the same $`C,D`$ from Appendix E. Take $`p_1=1,p_2=p`$ with fixed $`0\lt p\le1`$. Initialize $`a_i=1/4`$, $`u_i=w_i=p_i\epsilon`$, $`b=r_i=0`$. The three schedules withhold the copy gradient from neither gain, the first gain, or both gains, until time $`W=4`$.

**Reference gains.** In the copy-only process, the initial error $`e_C=1/4`$ decays at rate $`(1+n)/2`$ until $`W`$, where $`n=\beta_1(0)+\beta_2(0)`$. It then decays at rate $`3/2`$. Put $`q_0=\exp(-(1+n)W/2)`$. Integrating $`\dot a_i=\beta_i e_C`$ yields

```math
g_i=\frac14+\frac12\left[\frac{\beta_i(0)(1-q_0)}{1+n}+\frac{q_0}{3}\right].
```

| Copy contribution withheld from | $`g_1`$ | $`g_2`$ |
|---|---:|---:|
| Neither | 0.41667 | 0.41667 |
| First | 0.25305 | 0.49847 |
| Both | 0.27256 | 0.27256 |

**Claim.** For each fixed $`p`$ and schedule, the time to $`D=0.05`$ is

```math
T=\min_{i=1,2}
\left\{\frac{3\pi}{g_i p_i\epsilon}
-\frac{4}{3g_i}\log(1/\epsilon)\right\}+O(1).
```

The leading term is the one in Section 8. In particular, the asymptotic single-edit time relative to ordinary training is $`(5/12)/\max(g_1,p g_2)`$ with the single-edit gains. Its crossover is $`p_\star=(5/12)/g_2\simeq0.835885`$. At equality the leading terms tie and the logarithmic correction gives a delay. The expansion is pointwise in $`p`$.

**First position to move.** The invariant from Appendix E holds separately on each path, $`\lambda_i=u_i^2=p_i^2\epsilon^2+J_0(r_i)`$. Stop at the first time $`t_\star`$ that either $`r_i`$ reaches a small fixed $`\xi\gt 0`$. Temporarily stop also if either gain leaves $`[1/8,1]`$.

Until stopping, small enough $`\epsilon,\xi`$ give $`0\le D\lt 0.05`$, $`\theta_i=O(\lambda_i r_i)`$ and $`\dot r_i\asymp\lambda_i`$. Changing variables gives $`\int_0^t H_i\,ds=O(r_i(t)^2)`$. The common residual obeys

```math
\dot e_C=-\frac{1+\beta_1+\beta_2}{2}e_C-\frac{H_1+H_2}{2}.
```

The damping rate is at least $`1/2`$. Solving this linear equation bounds both the absolute deviation from the copy-only residual and its time integral by a constant times $`\sum_i\int_0^t H_i\,ds`$. Integrate the gain equations to obtain

```math
|a_i-a_i^{\rm cp}|+|e_C-e_C^{\rm cp}|=O(r_1^2+r_2^2).
```

The reference gains stay in $`[1/4,1/2]`$, so choosing $`\xi`$ small rules out stopping because of a gain. The lower bound on $`\dot r_i`$ makes $`t_\star`$ finite for each $`\epsilon\gt 0`$. Continuous dependence on the zero-seed solution on fixed time intervals gives $`t_\star\to\infty`$.

As in Appendix E, $`\int_0^{t_\star} r_i^2\,dt`$ and $`\int_0^{t_\star}\theta_i\,dt`$ are bounded uniformly. The reference gains converge exponentially after $`W`$. Since $`2A_i=a_i(1-2D)(1-\theta_i^2)`$, it follows that

```math
P_i(r_i(t)):=\int_0^{r_i(t)}
\frac{2\,dx}{[p_i^2\epsilon^2+J_0(x)]\alpha'(x)}
=\int_0^t 2A_i(s)\,ds=g_i t+O(1).
```

At $`t_\star`$ one path attains $`\xi`$ and neither exceeds it. Hence $`t_\star=\min_i P_i(\xi)/g_i+O(1)`$. The expansion in Appendix E, now with seed $`p_i\epsilon`$, proves the formula for $`t_\star`$.

**Why the output follows within bounded time.** At fixed $`p`$, the two expanded candidate times either diverge from one another or agree through both terms. In the first case, the slower path has a divergent remaining integral to $`\xi`$ at $`t_\star`$. Its position must tend to zero because the integrand is bounded away from the origin. Its two matching weights then vanish as well. In the second case the gains and seed scales are identical, so the two paths are symmetric.

Suppose the remaining time to $`D=0.05`$ were unbounded along a sequence of seeds tending to zero. Extract a convergent subsequence of the bounded states at $`t_\star`$. In the limiting state the edit is over, $`k=1`$ or $`2`$ identical active paths are at $`r=\xi`$, and any inactive path has zero position and matching weights forever. The estimates above give $`a(0)\gt 0.22`$ for the active gain and $`|e_C(0)|\lt 0.02`$ on resetting the time origin, for sufficiently small fixed $`\xi`$.

Up to the slightly larger threshold $`D=0.06`$, write $`H=e_D\theta\ge0`$ on an active path. Solving $`\dot e_C=-3e_C/2-kH/2`$ and integrating $`\dot a=e_C+H`$ yields

```math
a(t)\ge a(0)-\tfrac23|e_C(0)|+(1-k/3)\int_0^t H(s)\,ds\gt 0.18.
```

Thus $`\theta\le0.12/(ka)\le2/3`$. The invariant bounds $`r`$ above, while $`r\ge\xi`$ together with the gain and error bounds gives a strictly positive lower bound on $`\dot r`$ throughout that interval. The limiting trajectory must reach $`0.06`$ in finite time. By continuous dependence, nearby trajectories then exceed $`0.05`$ within bounded time, a contradiction. This completes the proof.

### Appendix G. Experimental details

#### What is paired?

In the attention-plus-MLP experiments, every comparison within a seed uses the same initial weights and training examples, apart from the specified change. In the positional-bias study the one scalar bias differs by design. The fixed balanced sets for estimating the edit and measuring crossings are distinct from the training stream. Different training seeds share evaluation examples.

| Figure | Training seeds | What varies |
|---|---|---|
| 5 | 101–116 | Initial lag-one bias $`-0.5,0,+0.5`$. The figure shows the two extremes. |
| 6 | 301–316 | Ordinary, final-head edit, gradient control. A separate continuation resets Adam in all three. |
| 7 | 200–219 | Separate attention-only experiment with a forecast fixed before each continuation. |
| 8 | 301–316, 701–708, 801–808 | Two-layer replays and three- and four-layer pilots, respectively. |
| 9 | 901–908, 1001–1008 | Seven conditions per seed, with pre-Adam gradient controls. |
| 10 | 1101–1108, 1201–1208 | Seven conditions per seed, with adjacent keys randomized and step displacements matched. |
| 11 | Same as Figures 9 and 10 | Secondary half-target analysis. No new seeds. |

#### Prompts and models

Sample three distinct letters from twelve. Assign two of them as the adjacent keys. In each four-token block the other two letters are randomly ordered, followed by the key and an independent fair sign. Distribute two identical blanks before, between or after the blocks by drawing two gap indices independently and uniformly. Append one of the two keys as the query with equal probability. Total length is eleven. The task in Figure 10 additionally exchanges the adjacent keys with probability $`1/2`$ and recomputes the label.

For a fixed layout, the original balanced bank enumerates both global key assignments, both queries and all four sign pairs. The randomized bank also pairs each prompt with its adjacent-only reversal. The timing studies use 32 layouts each for gradient estimation and scoring. The patch experiment evaluates 128 layouts.

The transformers have residual width 32, one causal softmax head per block, pre-layer normalization, a GELU MLP of hidden width 64, learned absolute positions and trainable relative logit biases. A linear readout returns a scalar at the query position. We train with half mean squared error, AdamW at learning rate $`0.003`$, zero weight decay and batch size 96. All the timing runs start the first head's lag-one bias at $`+0.5`$.

The source patches in Figure 5 operate on the first head's individual summands $`\pi_{ij}W_O W_V h_j`$ at both sign destinations $`i`$, where $`h_j`$ is the normalized input and $`\pi_{ij}`$ the attention probability. We rerun the local MLP and the computation downstream. For the separate input-swap classification, exchange just the adjacent letters and score against the old labels. Conditional on clean $`D\ge0.4`$ and conflict accuracy at least 95%, classify swapped $`D\lt -0.25`$ as direct, $`D\gt 0.25`$ as exclusion, and leave the rest unclassified. This input swap is outside the original training distribution.

#### Gradient edits and endpoints

For a selected head's value and output parameters $`A`$, replace the stochastic loss gradient during updates 0 through 24 by

```math
G_A^{\rm batch}+(1-2\widehat C)\nabla_A\widehat C.
```

The plus sign cancels a contribution to *descent* because the optimizer takes a negative step. The hats indicate the balanced intervention bank. This is an estimate of the population contribution. The stochastic minibatch need not be balanced. Other gradients are ordinary gradients at the resulting network's current weights.

For the first control, project a fixed random vector off the current $`\nabla_A C,\nabla_A D`$ at each step, then match its norm to that of the paired intervention before Adam. For the second control, use the same projection and scale it to the norm of the difference between the edited and unedited Adam steps at the intervention's current weights and optimizer state. Apply the offset after the control's own ordinary step. Match separately for each head and update. Neither procedure matches the entire optimizer trajectory.

We evaluate the timing runs every five updates and interpolate first crossings linearly. Two-layer runs last 1,000 updates. The deeper runs stop after the first logged $`D\ge0.25`$ at or after step 25, with a cap of 750. No deeper run missed either threshold. Their final checkpoints have unequal ages. The separate positional-bias runs last 1,500 updates.

For a set of edited heads $`S`$, let $`d(S)=T_{\rm edit}(S)-T_{\rm control}(S)`$ at $`D=0.05`$. The comparison with additivity is $`d(F\cup M)-d(F)-d(M)`$ within each seed, with $`F`$ final and $`M`$ middle. Here are the medians and full ranges for the joint intervention. Units are optimizer updates.

| Task | Layers | Joint delay at $`D=0.05`$ | Joint delay at $`D=0.25`$ | Extra gap at half-target |
|---|---:|---:|---:|---:|
| Original | 3 | 66.1 [35.7, 145.7] | 84.0 [33.7, 159.8] | 80.8 |
| Original | 4 | 37.6 [11.9, 72.6] | 50.1 [17.8, 69.0] | 44.3 |
| Randomized | 3 | 44.3 [27.2, 58.4] | 48.8 [31.6, 77.2] | 44.0 |
| Randomized | 4 | 31.4 [8.8, 59.2] | 32.4 [11.6, 92.5] | 26.1 |

The last column takes the median *after* subtracting the delay in half-copy from the delay in half-selection within each seed. Brackets give the minimum and maximum across seeds. There are eight independent seed pairs in each row.

#### The earlier forecast

The [attention-only study](https://github.com/aniket-desh/coupled-tensor-networks/blob/induction-followup/studies/induction_attention/copy_transfer/README.md) used a different exchangeable two-source task, width 64, head width 32, two blocks, SGD at learning rate $`0.1`$ and batch size 128. Time equals learning rate times updates. We intervened in the final head for 20 time units from an early checkpoint and interpolated the $`D=0.05`$ crossing in $`\log D`$.

The forecast used $`g=\sigma_{\max}(\partial D/\partial M)/\sqrt{d_{\rm head}}`$ for the final score matrix $`M`$. If the intervention reduced that gain by a predicted fraction $`\Delta`$, the model predicted an extra wait of approximately

```math
\left[(1-\Delta)^{-0.665}-1\right]\frac{0.518}{g_{\rm fork}}.
```

The constants and rule for estimating $`\Delta`$ were calibrated on development seeds. The original forecast put 13 of 20 delays within 40% of the prediction, one short of the specified target, and missed the constant-baseline criterion. The later replay ran 100 deterministic gradient steps of size $`0.2`$ on a fixed bank to estimate the gain deficit, keeping the calibration unchanged. This was a diagnostic on the same 20 seeds. It would take a fresh forecast test to establish an improvement.

[Back to the opening question](#1-how-we-got-here)

