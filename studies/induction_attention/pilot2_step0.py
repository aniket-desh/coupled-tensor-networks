"""Pilot 2, step 0: check the theory agent's two criticisms of pilot 1 against the code. No training.
Usage (repository root): python -m studies.induction_attention.pilot2_step0  -> pilot2/results/step0.json

(a) Positional shortcut of the old sampler (tf.sample). Enumerate its legal placements (p_m, p_o) with their exact
    probabilities P(p_m) P(p_o | p_m) = (1/10) (1/n(p_m)), where n(p) is the number of legal partners of p (8 at the
    two edge positions, 7 inside). The squared-loss-optimal predictor that sees the two source positions and values
    but not which key matches is F = P(a matches | {a, b}) v_a + P(b matches | {a, b}) v_b. Its D is computed with
    the code's own readout tf.CD on a family bank in which each (p_m, p_o) appears with multiplicity proportional to
    its probability (56 / n(p_m): 7 or 8 copies), so the uniform family mean in CD is the exact population mean.
    The enumerated placement probabilities are also compared with 10^6 draws of tf.sample.
(b) What the old routing probe (tf.routing) compares: the token types at the two resampled positions, and which
    member of each value family it uses.
"""
from collections import Counter
from fractions import Fraction
from pathlib import Path

import torch

from ctn import io
from . import tf
from .pilot import bank

torch.set_num_threads(1)
HERE = Path(__file__).parent


def placements(L=tf.TASK['L']):
    P = L - 2  # key positions 0..L-3
    n = {p: sum(abs(q - p) >= 2 for q in range(P)) for p in range(P)}
    prob = {(pm, po): Fraction(1, P) * Fraction(1, n[pm]) for pm in range(P) for po in range(P) if abs(po - pm) >= 2}
    return n, prob


def shortcut():
    n, prob = placements()
    assert sum(prob.values()) == 1
    # Bayes posterior that the source at a matches, given the unordered pair {a, b}
    post = {(a, b): prob[a, b] / (prob[a, b] + prob[b, a]) for (a, b) in prob}
    # exact D by hand from the posterior: D = E[(v_m - v_o) F]/2 with F = p v_m + (1-p) v_o -> (2p - 1)/2 per layout
    D_exact = sum(prob[k] * (2 * post[k] - 1) / 2 for k in prob)
    # the same through tf.CD on a family bank with exact multiplicities
    mult = {k: int(prob[k] * 560) for k in prob}  # 560 = 10 * 56; 7 copies for edge p_m, 8 for interior
    assert all(Fraction(mult[k], 560) == prob[k] for k in prob)
    rows = [k for k in prob for _ in range(mult[k])]
    pm = torch.tensor([r[0] for r in rows]).repeat_interleave(4)
    po = torch.tensor([r[1] for r in rows]).repeat_interleave(4)
    vm = torch.tensor([1., 1., -1., -1.], dtype=torch.float64).repeat(len(rows))
    vo = torch.tensor([1., -1., 1., -1.], dtype=torch.float64).repeat(len(rows))
    p = torch.tensor([float(post[r]) for r in rows], dtype=torch.float64).repeat_interleave(4)
    F = p * vm + (1 - p) * vo
    cd = tf.CD(F, dict(vm=vm, vo=vo))
    # empirical placement frequencies of the actual sampler
    N = 10 ** 6
    b = tf.sample(N, torch.Generator().manual_seed(11))
    cnt = Counter(zip(b['pm'].tolist(), b['po'].tolist()))
    max_dev = max(abs(cnt[k] / N - float(prob[k])) for k in prob)
    se = max((float(prob[k]) * (1 - float(prob[k])) / N) ** 0.5 for k in prob)
    assert set(cnt) == set(prob)
    chi2 = sum((cnt[k] - N * float(prob[k])) ** 2 / (N * float(prob[k])) for k in prob)  # 71 degrees of freedom
    edge_int = {f'P(match at {a} | {{{a},{b}}})': str(v) for (a, b), v in post.items() if (a, b) in ((0, 5), (5, 0))}
    return dict(n_partners=n, D_exact=str(D_exact), D_exact_float=float(D_exact), D_via_tfCD=cd['D'],
                C_via_tfCD=cd['C'], posterior_examples=edge_int, n_layouts=len(prob),
                sampler_max_abs_dev_from_enumeration=max_dev, sampler_binomial_se_max=se, sampler_draws=N,
                sampler_chi2=chi2, sampler_chi2_dof=len(prob) - 1)


def routing_probe():
    """Re-run the selection-bank slicing and resampling of tf.routing and record the token types it changes."""
    voc = tf.vocab()
    b = bank('selection')
    toks, pm = b['toks'][::4], b['pm'][::4]
    members = dict(vm=b['vm'][::4].unique().tolist(), vo=b['vo'][::4].unique().tolist())
    keep = pm >= 1
    toks, pm = toks[keep], pm[keep]
    k0, k1 = voc['keys']
    f0, f1 = voc['fillers']
    typ = lambda t: 'key' if k0 <= t < k1 else 'filler' if f0 <= t < f1 else 'value'
    prev_types = Counter(typ(t) for t in toks[torch.arange(len(toks)), pm].tolist())
    # the comparison position in tf.routing is drawn among positions < p_m that hold fillers
    isf = (toks >= f0) & (toks < f1) & (torch.arange(toks.shape[1])[None] < pm[:, None])
    return dict(member_used=members, predecessor_token_types=dict(prev_types),
                comparison_position='uniform among positions < p_m holding a filler (resampled to another filler)',
                predecessor_change='key at p_m = j-1 resampled to another key', n_prompts_used=int(len(toks)),
                frac_with_a_comparison_filler=float(isf.any(1).double().mean()),
                frac_of_families_dropped_pm0=float(1 - keep.double().mean()))


if __name__ == '__main__':
    out = dict(shortcut=shortcut(), routing_probe=routing_probe())
    print(out)
    io.save_json(HERE / 'pilot2' / 'results' / 'step0.json', out)
