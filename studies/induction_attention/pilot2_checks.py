"""Correctness checks for pilot 2's sampler and readouts (tf.sample(exch=True), tf2.py). Raises on failure.
Usage (repository root): python -m studies.induction_attention.pilot2_checks  -> pilot2/results/checks.json"""
from collections import Counter
from pathlib import Path

import torch

from ctn import io
from . import tf, tf2
from .pilot import bank as old_bank
from .pilot2_step0 import placements

torch.set_num_threads(1)
HERE = Path(__file__).parent


def main():
    out = {}
    voc = tf.vocab()
    L, NK = tf.TASK['L'], tf.TASK['NK']
    # 1. exchangeable sampler: same task invariants, (p_m, p_o) distribution symmetric (chi-square against the
    #    symmetrized enumeration), and the old stream untouched when exch=False (checked in pilot2_step0 / by hash)
    N = 10 ** 6
    b = tf.sample(N, torch.Generator().manual_seed(12), exch=True)
    T, pm, po, ar = b['toks'], b['pm'], b['po'], torch.arange(N)
    assert ((pm - po).abs() >= 2).all() and (T[:, -1] == T[ar, pm]).all() and (T[ar, pm] != T[ar, po]).all()
    assert ((T[ar, pm + 1] == voc['E']) == (b['vm'] > 0)).all() and ((T[ar, po + 1] == voc['E']) == (b['vo'] > 0)).all()
    _, prob = placements()
    pex = {(a, c): (prob[a, c] + prob[c, a]) / 2 for (a, c) in prob}
    cnt = Counter(zip(pm.tolist(), po.tolist()))
    out['exch_sampler_chi2'] = sum((cnt[k] - N * float(pex[k])) ** 2 / (N * float(pex[k])) for k in pex)
    out['exch_sampler_chi2_dof'] = len(pex) - 1
    # 2. the exchangeable bank: structure
    eb = tf2.exch_bank(512, torch.Generator().manual_seed(13))
    T, pm, po = eb['toks'], eb['pm'], eb['po']
    ar = torch.arange(len(T))
    assert (T[:, -1] == T[ar, pm]).all() and (T[ar, pm] != T[ar, po]).all() and ((pm - po).abs() >= 2).all()
    g8 = lambda x: x.view(-1, 8)
    assert (g8(pm)[:, :4] == g8(po)[:, 4:]).all() and (g8(po)[:, :4] == g8(pm)[:, 4:]).all()  # roles swap
    nonq = T.clone(); nonq[:, -1] = 0
    # within a layout all 8 prompts share every token except the two values and the query
    vpos = torch.zeros_like(T, dtype=torch.bool); vpos[ar, pm + 1] = True; vpos[ar, po + 1] = True
    base = nonq.masked_fill(vpos, -1).view(-1, 8, L)
    assert (base == base[:, :1]).all()
    assert (g8(eb['vm'])[:, :4] == torch.tensor([1., 1, -1, -1], dtype=torch.float64)).all()
    out['bank_structure'] = 'ok'
    # 3. a key-blind positional copier has D = 0 on the exchangeable bank: (a) attn2 with every key token embedded
    #    as the same vector (it can read positions and values but not which key the query equals), (b) step 0's Bayes
    #    predictor (posterior 7/15 vs 8/15), (c) an arbitrary random table of (p_a, v_a, p_b, v_b)
    m = tf.build('attn2', 3)
    with torch.no_grad():
        m.E[:NK] = m.E[0]
        Fe = m(eb['toks'])
        Fo = m(old_bank('selection', n=512)['toks'])
    out['keyblind_net_D_exch'] = tf.CD(Fe, eb, group=8)['D']
    out['keyblind_net_D_oldbank_for_contrast'] = tf.CD(Fo, old_bank('selection', n=512))['D']
    _, prob = placements()
    post = {(a, c): float(prob[a, c] / (prob[a, c] + prob[c, a])) for (a, c) in prob}
    p = torch.tensor([post[a, c] for a, c in zip(pm.tolist(), po.tolist())], dtype=torch.float64)
    out['bayes_old_posterior_D_exch'] = tf.CD(p * eb['vm'] + (1 - p) * eb['vo'], eb, group=8)['D']
    tab = torch.randn(L, L, 2, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    lo, hi = torch.minimum(pm, po), torch.maximum(pm, po)
    vlo = torch.where(pm < po, eb['vm'], eb['vo']); vhi = torch.where(pm < po, eb['vo'], eb['vm'])
    Ft = tab[lo, hi, (vlo > 0).long(), (vhi > 0).long()]
    out['random_table_D_exch'] = tf.CD(Ft, eb, group=8)['D']
    # 4. patching: patching layer 1's own clean residual is the identity; patching at j leaves positions < j alone
    m = tf.build('attn2', 4)
    with torch.no_grad():
        F0, tr = m(eb['toks'], trace=True)
        F1 = m(eb['toks'], patch=(pm + 1, tr[0]['h'][ar, pm + 1]))
        F2, tr2 = m(eb['toks'], trace=True, patch=(pm + 1, torch.zeros_like(tr[0]['h'][ar, pm + 1])))
    out['patch_identity_err'] = (F1 - F0).abs().max().item()
    early = torch.arange(L)[None] < (pm + 1)[:, None]
    out['patch_causality_err'] = (tr2[1]['h'] - tr[1]['h'])[early].abs().max().item()
    # 5. loss identity on the exchangeable bank, and the growth decomposition against a full-gradient step
    X, Z = eb['vm'] + eb['vo'], eb['vm'] - eb['vo']
    r = tf.CD(F0, eb, group=8)
    res = F0 - r['C'] * X - r['D'] * Z
    Lb = (0.5 * (F0 - eb['vm']) ** 2).mean()
    out['loss_identity_err_exch'] = abs(Lb - (0.5 - r['C']) ** 2 - (0.5 - r['D']) ** 2 - 0.5 * (res ** 2).mean()).item()
    for name in ('attn2', 'shift1'):
        m = tf.build(name, 5)
        gr = tf2.growth(m, eb, etas=(1e-2, 1e-3, 1e-4))
        v = gr['validation']
        out[f'growth_step_relerr_{name}'] = [abs(x['measured'] - x['predicted']) / abs(x['predicted']) for x in v]
        out[f'growth_parts_err_{name}'] = max(abs(f['total'] - f['self'] - f['cross'] - f['resid']) for f in gr['fine'].values())
        out[f'growth_groups_{name}'] = sorted(gr['fine'])
    # 6. routing_tm: replacing a key by itself changes nothing (trivial), and rho_tm lies in (0, 1) on a random net
    out['rho_tm_random_attn2'] = tf2.routing_tm(tf.build('attn2', 6), eb, torch.Generator().manual_seed(7))
    print(out)
    tol = dict(keyblind_net_D_exch=1e-14, bayes_old_posterior_D_exch=1e-15, random_table_D_exch=1e-15,
               patch_identity_err=0.0, patch_causality_err=0.0, loss_identity_err_exch=1e-12)
    bad = {k: out[k] for k, v in tol.items() if not abs(out[k]) <= v}
    assert not bad, bad
    assert 30 < out['exch_sampler_chi2'] < 125, out['exch_sampler_chi2']  # 71 dof, far outside 1e-4 tails
    for name in ('attn2', 'shift1'):
        e = out[f'growth_step_relerr_{name}']
        assert e[2] < 1e-3 and e[2] < e[1] < e[0], e  # first-order agreement, error shrinks with eta
        assert out[f'growth_parts_err_{name}'] < 1e-12
    io.save_json(HERE / 'pilot2' / 'results' / 'checks.json', dict(values=out, tolerances=tol))
    print('pilot 2 checks passed')


if __name__ == '__main__':
    main()
