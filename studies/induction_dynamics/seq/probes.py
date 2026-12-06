"""Matched probe families for Experiment 6 on the 16-leaf retrieval TreeTN, and the C, D readout from the margin.

Layout of a retrieval input (studies/lang/processes.py): pairs m = 0..6 on leaves (2m, 2m+1) with 7 distinct keys,
the query on leaf 14 (equal to exactly one key), a blank on leaf 15. One root output: logits z over the 8 values.

A family fixes a designated source pair at m* = 3 (key leaf 6, value leaf 7; the value sits 7 leaves before the
query, and pair 3 meets the query only at the root), a competitor pair at position c != m*, tokens K != K' (keys),
B != E (the swapped values), F (the competitor's value, F not in {B, E}), and a filler of five other pairs whose keys
are the five tokens not in {K, K'} minus one, and whose values avoid {B, E}. The query is K in every prompt.
Following the sibling design (persistence/induction/pythia/prompts.py: match and control swap the two keys), match
and mismatch swap the keys of the designated and competitor pairs, so the four prompts of a family are

    match-B     pair m* = (K, B),  pair c = (K', F),  query K   -> target B
    match-E     pair m* = (K, E),  pair c = (K', F),  query K   -> target E
    mismatch-B  pair m* = (K', B), pair c = (K, F),   query K   -> target F
    mismatch-E  pair m* = (K', E), pair c = (K, F),   query K   -> target F

Retrieval needs distinct keys and a query equal to one of them, so "mismatch" necessarily means another pair matches;
the key swap keeps the token multiset and the query leaf fixed between match and mismatch.

Readout. m = z_E - z_B at the root (invariant to a constant shift of the logits). Per family
Delta_+ = m(match-E) - m(match-B), Delta_- = m(mismatch-E) - m(mismatch-B), and over a bank
C = mean(Delta_+ + Delta_-) / 4, D = mean(Delta_+ - Delta_-) / 4. With v = +1 for E, -1 for B and g = +1 for match,
-1 for mismatch, these equal the projections C = E[v m] and D = E[g v m] over the bank's prompts (brief, Section 5).
Relabelling B <-> E maps m -> -m and v -> -v, so Delta is unchanged: B/E orientation needs no counterbalancing.

Counterbalancing (exact, per bank): every (K, c, B, E) cell with K in 0..7, c in the six other pair positions and
(B, E) an ordered pair of distinct tokens, 8 x 6 x 56 = 2688 families. Within each (K, c) the offsets K' - K mod 8 in
1..7 each occur 8 times (assigned to the 56 (B, E) pairs by a seeded permutation), so K' is balanced too. c covers
three positions before the designated pair (0, 1, 2: left half, same level-3 node) and three after (4, 5, 6: right
half, nearer the query), which balances source order and recency of the competing source.
Discovery and held-out banks are the same cells with independent fills (K', F, filler) from different seeds."""
import itertools

import numpy as np
import torch

V, M_STAR, QUERY, BLANK_LEAF = 8, 3, 14, 15
COMPETITORS = (0, 1, 2, 4, 5, 6)
PAIRS_BE = [(b, e) for b, e in itertools.permutations(range(V), 2)]  # 56 ordered (B, E)
CONDITIONS = ('match-B', 'match-E', 'mismatch-B', 'mismatch-E')
SIGN_V = np.array([-1, 1, -1, 1])  # v: +1 for E
SIGN_G = np.array([1, 1, -1, -1])  # g: +1 for match
DISC_SEED, HELD_SEED = 60_001, 60_002
# Follow-up banks (2026-12-06): fresh fillers at m* = 3, and a held-out designated source position m* = 1 (leaves
# 2, 3; 11 leaves before the query, meeting it only at the root, like m* = 3) with its own selection bank.
BANKS = {'disc': (DISC_SEED, 3), 'held': (HELD_SEED, 3), 'fresh': (60_003, 3),
         'pos1_select': (60_011, 1), 'pos1_held': (60_012, 1)}


def families(seed, m_star=M_STAR):
    """One bank: dict of int arrays over the 2688 families (K, Kp, B, E, F, c, okeys (n, 5), ovals (n, 5),
    oslots (n, 5) = the other pair positions in increasing order)."""
    rng = np.random.default_rng(seed)
    rows = []
    competitors = tuple(m for m in range(7) if m != m_star)  # = COMPETITORS for m* = 3, so those banks are unchanged
    for K in range(V):
        for c in competitors:
            offs = rng.permutation(np.repeat(np.arange(1, V), len(PAIRS_BE) // (V - 1)))
            for j, (B, E) in enumerate(PAIRS_BE):
                Kp = (K + offs[j]) % V
                F = rng.choice([t for t in range(V) if t not in (B, E)])
                okeys = rng.permutation([t for t in range(V) if t not in (K, Kp)])[:5]
                ovals = rng.choice([t for t in range(V) if t not in (B, E)], 5)
                oslots = [m for m in range(7) if m not in (m_star, c)]
                rows.append((K, Kp, B, E, F, c, okeys, ovals, oslots))
    cols = list(zip(*rows))
    names = ('K', 'Kp', 'B', 'E', 'F', 'c', 'okeys', 'ovals', 'oslots')
    fam = {n: np.array(v, dtype=np.int64) for n, v in zip(names, cols)}
    fam['m_star'] = np.int64(m_star)
    return fam


def render(fam):
    """Token ids (n, 4, 16) in CONDITIONS order."""
    n = len(fam['K'])
    r = np.arange(n)
    base = np.full((n, 16), V, dtype=np.int64)  # blank on leaf 15
    for j in range(5):
        base[r, 2 * fam['oslots'][:, j]] = fam['okeys'][:, j]
        base[r, 2 * fam['oslots'][:, j] + 1] = fam['ovals'][:, j]
    base[:, QUERY] = fam['K']
    base[r, 2 * fam['c'] + 1] = fam['F']
    x = np.repeat(base[:, None], 4, axis=1)
    ms = int(fam.get('m_star', M_STAR))
    for ci, cond in enumerate(CONDITIONS):
        match, val = cond.split('-')
        k_src, k_cmp = (fam['K'], fam['Kp']) if match == 'match' else (fam['Kp'], fam['K'])
        x[r, ci, 2 * ms] = k_src
        x[r, ci, 2 * fam['c']] = k_cmp
        x[r, ci, 2 * ms + 1] = fam['B'] if val == 'B' else fam['E']
    return torch.from_numpy(x)


def bank(which):
    """(fam, x (n, 4, 16)) for a bank named in BANKS ('disc', 'held', and the follow-up's 'fresh', 'pos1_select',
    'pos1_held')."""
    seed, m_star = BANKS[which]
    fam = families(seed, m_star)
    return fam, render(fam)


def margins(logits, fam):
    """m = z_E - z_B, (n, 4), from logits (n, 4, 8)."""
    B = torch.as_tensor(fam['B'], device=logits.device)[:, None, None].expand(-1, 4, 1)
    E = torch.as_tensor(fam['E'], device=logits.device)[:, None, None].expand(-1, 4, 1)
    return (logits.gather(2, E) - logits.gather(2, B))[..., 0]


def readout(m):
    """Delta_+, Delta_- per family and the bank's C, D from margins m (n, 4) (differentiable)."""
    dp, dm = m[:, 1] - m[:, 0], m[:, 3] - m[:, 2]
    return dict(dplus=dp, dminus=dm, C=(dp + dm).mean() / 4, D=(dp - dm).mean() / 4)


def model_logits(model, x, chunk=8192):
    """Root logits (n, 4, 8) for prompts x (n, 4, 16); keeps the graph (used for gradients)."""
    flat = x.reshape(-1, 16).to(next(model.parameters()).device)
    z = torch.cat([model(flat[i:i + chunk]) for i in range(0, len(flat), chunk)])
    return z.reshape(x.shape[0], 4, -1)


def CD(model, fam, x):
    """Differentiable C, D (and Delta_+/-) of `model` on a bank."""
    return readout(margins(model_logits(model, x), fam))


def bayes_CD(proc, fam, x):
    """C, D of the exact Bayes posterior's log-probabilities on the bank (the task's logit scale)."""
    lp = torch.log(proc.bayes(x.reshape(-1, 16))).reshape(x.shape[0], 4, -1)
    return readout(margins(lp, fam))
