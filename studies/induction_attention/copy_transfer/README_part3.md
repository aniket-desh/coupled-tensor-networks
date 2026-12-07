## Part 3 (exploratory): what layer 1 computes at the later value position

Swapping the two source keys changes layer 1's state at the later value position almost nowhere that D can see. At
onset, patching the swapped state into the clean run moves D by 1.5% of D (median over ten seeds, range 1.0-2.7%), while
replacing the predecessor key with a third key at the same site removes 38.5% (36-45%). Before onset the swap effect is
smaller still (0.0-0.2% of D at D = 0.0005 and 0.002). So the layer-1 state that selective copying reads at the later
value position records which keys have appeared before it, not which of them came immediately before. This matches
pilot 2's finding that type-matched predecessor routing stays at 0.50 through onset, and it is evidence about one site
in one model, with no preregistered prediction.

**Procedure** (`../copy_keyswap.py`, `keyswap.json`). On pilot 2's saved checkpoints of the exchangeable-sampler runs
(attn2, lr 0.1, init 1, development seeds 0-9), at the first checkpoint with D_sel >= 0.0005, 0.002, 0.01 and 0.05, for
every prompt of the selection bank (2121; 1024 layouts x 2 query choices x 4 value assignments): exchange the two source
keys, keeping positions, values and the query token fixed; run the model on that prompt; patch the residual stream after
layer 1 at the later value position j = max(p_m, p_o) + 1 into the clean run at j only. At j the swapped prompt's
visible prefix holds the same two key identities as the clean one, and only their order differs. The reference patch
replaces the key at j - 1 by a third key (pilot 2's patching, moved to the later value position); a self-patch gives
exactly zero, which checks the patching path.

The change in D by cell, as each cell's contribution to the whole-bank change in units of the whole-bank D (so the four
order cells add up to the total; median [range] over seeds):

| D level | swap, query = later source | swap, query = earlier source | third key, query = later | third key, query = earlier | swap, all | third key, all |
|---|---|---|---|---|---|---|
| 0.0005 | -0.000 [-0.004, 0.010] | 0.001 [-0.005, 0.009] | 0.475 [0.270, 0.566] | -0.002 [-0.022, 0.020] | 0.000 [-0.006, 0.019] | 0.481 [0.261, 0.559] |
| 0.002 | 0.001 [-0.001, 0.009] | 0.001 [-0.002, 0.008] | 0.444 [0.371, 0.479] | -0.004 [-0.016, 0.010] | 0.002 [-0.003, 0.017] | 0.435 [0.361, 0.489] |
| 0.01 | 0.004 [0.002, 0.011] | 0.004 [0.002, 0.010] | 0.417 [0.396, 0.456] | -0.009 [-0.023, 0.004] | 0.008 [0.004, 0.021] | 0.409 [0.377, 0.461] |
| 0.05 | 0.008 [0.006, 0.015] | 0.006 [0.005, 0.012] | 0.396 [0.366, 0.450] | -0.011 [-0.033, 0.006] | 0.015 [0.010, 0.027] | 0.385 [0.360, 0.454] |

Within each query choice the two source orders give the same numbers to within 0.016 (`keyswap.json`, cells "a first"
and "b first"): the swap effect does not depend on which source came first. The third-key effect sits entirely in
prompts whose query matches the later source, where the later value is the one to copy; when the query matches the
earlier source, the later value position's state does not matter to D, in line with a computation that marks a value
by the set of keys that precede it. (The earlier value's prefix holds only its own key, so "the query's key precedes
this value" singles out the later value only when the query matches the later key.)
