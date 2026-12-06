"""Correctness checks for tf.py. Usage: python -m studies.induction_attention.tf_checks  (raises on failure)."""
import math

import torch

from ctn import io
from . import tf
from .pilot import bank

torch.set_num_threads(1)


def main():
    out = {}
    voc = tf.vocab()
    b = tf.sample(2000, torch.Generator().manual_seed(5))
    n, L = b['toks'].shape
    ar = torch.arange(n)
    T, pm, po = b['toks'], b['pm'], b['po']
    keys = (T >= voc['keys'][0]) & (T < voc['keys'][1])
    vals = (T == voc['B']) | (T == voc['E'])
    assert ((pm - po).abs() >= 2).all() and (pm <= L - 3).all() and (po <= L - 3).all()
    assert (T[:, -1] == T[ar, pm]).all() and (T[ar, pm] != T[ar, po]).all()
    assert (keys.sum(1) == 3).all() and (vals.sum(1) == 2).all()  # two source keys + the query; two values
    assert ((T[ar, pm + 1] == voc['E']) == (b['vm'] > 0)).all() and ((T[ar, po + 1] == voc['E']) == (b['vo'] > 0)).all()
    out['data'] = 'ok'

    fam = bank('selection', n=256)
    X, Z = fam['vm'] + fam['vo'], fam['vm'] - fam['vo']
    junk = torch.randn(len(X) // 4, dtype=torch.float64).repeat_interleave(4)
    r = tf.CD(0.3 * X + 0.02 * Z + junk, fam)
    out['CD_identity_err'] = max(abs(r['C'] - 0.3), abs(r['D'] - 0.02))
    torch.manual_seed(0)
    m = tf.build('attn2', 3)
    with torch.no_grad():
        F = m(fam['toks'])
    r = tf.CD(F, fam)
    e = torch.tensor([0.5 - r['C'], 0.5 - r['D']], dtype=torch.float64)
    res = F - r['C'] * X - r['D'] * Z
    lhs = (0.5 * (F - fam['vm']) ** 2).mean()
    out['loss_decomposition_err'] = abs(lhs - (e ** 2).sum() - 0.5 * (res ** 2).mean()).item()

    # G = dD/dM against a central finite difference along a random direction of the last layer's score form
    for name in ('attn2', 'shift1'):
        m = tf.build(name, 4)
        gn = tf.gain(m, fam)
        dirn = torch.randn(m.d, m.d, dtype=torch.float64)
        dirn /= dirn.norm()
        h = 1e-5
        Dp = tf.CD(m(fam['toks'], delta=h * dirn).detach(), fam)['D']
        Dm = tf.CD(m(fam['toks'], delta=-h * dirn).detach(), fam)['D']
        out[f'G_fd_err_{name}'] = abs((Dp - Dm) / (2 * h) - (gn['G'] * dirn).sum().item())
        # normalized parameter perturbation: W_Q += h p r^T, W_K += h q r^T; the mixed second difference -> g up to
        # the curvature of D in M (softmax), so this is an agreement check (1%), not an identity
        l = m.n_layers - 1
        rr = torch.randn(m.dh, dtype=torch.float64)
        rr /= rr.norm()
        WQ0, WK0 = m.WQ[l].data.clone(), m.WK[l].data.clone()
        vals2 = {}
        hh = 1e-3
        for sq in (1, -1):
            for sk in (1, -1):
                m.WQ[l].data = WQ0 + sq * hh * torch.outer(gn['p'], rr)
                m.WK[l].data = WK0 + sk * hh * torch.outer(gn['q'], rr)
                vals2[sq, sk] = tf.CD(m(fam['toks']).detach(), fam)['D']
        m.WQ[l].data, m.WK[l].data = WQ0, WK0
        g_pert = (vals2[1, 1] - vals2[1, -1] - vals2[-1, 1] + vals2[-1, -1]) / (4 * hh ** 2)
        out[f'g_perturbation_rel_err_{name}'] = abs(g_pert - gn['g']) / gn['g']

    # causality: changing a token at position j leaves every earlier position's residual unchanged
    m = tf.build('attn2', 5)
    t1 = b['toks'][:64].clone()
    t2 = t1.clone()
    t2[:, 6] = (t2[:, 6] + 1) % voc['V']
    with torch.no_grad():
        tr1, tr2 = m(t1, trace=True)[1], m(t2, trace=True)[1]
    out['causality_err'] = max((a['out'][:, :6] - c['out'][:, :6]).abs().max().item() for a, c in zip(tr1, tr2))
    out['n_params'] = {k: tf.n_params(tf.build(k, 0)) for k in tf.MODELS}
    print(out)
    tol = dict(CD_identity_err=1e-12, loss_decomposition_err=1e-12, G_fd_err_attn2=1e-8, G_fd_err_shift1=1e-8,
               g_perturbation_rel_err_attn2=1e-2, g_perturbation_rel_err_shift1=1e-2, causality_err=0.0)
    bad = {k: out[k] for k, v in tol.items() if not out[k] <= v}
    assert not bad, bad
    io.save_json(tf.__file__.replace('tf.py', 'results/tf_checks.json'), dict(values=out, tolerances=tol))
    print('tf checks passed')


if __name__ == '__main__':
    main()
