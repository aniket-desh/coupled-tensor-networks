"""Correctness checks for Experiment 6's probes, readout, block pulses and branch resumption. A failure raises.

    python -m studies.induction_dynamics.seq.checks      -> ../followup/results/seq_checks.json
(the first round's results/checks.json stays as published)
"""
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from studies.induction_dynamics.seq import probes as Pr
from studies.induction_dynamics.seq import pulse as Pu
from studies.induction_dynamics.seq import train as Tr
from studies.lang import common as L
from studies.rhm import train as T

HERE = Path(__file__).resolve().parent


def check_bank(fam, x, proc):
    n = len(fam['K'])
    x = x.numpy()
    r = np.arange(n)
    # the B/E swap changes only the designated value leaf, from B to E
    for a, b in ((0, 1), (2, 3)):
        diff = x[:, a] != x[:, b]
        assert (diff.sum(1) == 1).all() and diff[:, 2 * Pr.M_STAR + 1].all()
        assert (x[:, a, 7] == fam['B']).all() and (x[:, b, 7] == fam['E']).all()
    # match and mismatch (same value) differ only at the two swapped key leaves, with identical token multisets
    for a, b in ((0, 2), (1, 3)):
        diff = x[:, a] != x[:, b]
        assert (diff.sum(1) == 2).all() and diff[:, 2 * Pr.M_STAR].all() and diff[r, 2 * fam['c']].all()
        assert (np.sort(x[:, a], 1) == np.sort(x[:, b], 1)).all()
    assert (x[:, :, Pr.QUERY] == fam['K'][:, None]).all() and (x[:, :, Pr.BLANK_LEAF] == Pr.V).all()
    # valid retrieval inputs; Bayes argmax is the designated value on match, the competitor's value F on mismatch
    flat = torch.from_numpy(x.reshape(-1, 16))
    assert proc.valid(flat).all()
    am = proc.bayes(flat).argmax(1).reshape(n, 4).numpy()
    assert (am[:, 0] == fam['B']).all() and (am[:, 1] == fam['E']).all()
    assert (am[:, 2] == fam['F']).all() and (am[:, 3] == fam['F']).all()
    # B and E occur only at the designated value leaf (not as F, not among the other values)
    vals = np.concatenate([fam['ovals'], fam['F'][:, None]], 1)
    assert not ((vals == fam['B'][:, None]) | (vals == fam['E'][:, None])).any()
    # exact counterbalancing
    cnt = lambda a: np.unique(a, return_counts=True, axis=0)[1]
    assert set(cnt(fam['K'])) == {n // 8} and set(cnt(fam['c'])) == {n // 6}
    assert set(cnt(np.stack([fam['B'], fam['E']], 1))) == {n // 56}
    assert set(cnt(fam['Kp'])) == {n // 8} and set(cnt(fam['B'])) == {n // 8} and set(cnt(fam['E'])) == {n // 8}
    assert set(cnt(np.stack([fam['K'], fam['c'], (fam['Kp'] - fam['K']) % 8], 1))) == {8}
    before = np.isin(fam['c'], (0, 1, 2)).sum()
    assert before == n // 2
    return dict(n_families=n, per_K=n // 8, per_c=n // 6, per_BE=n // 56, competitor_before=int(before))


def main():
    torch.set_num_threads(1)
    out = {}
    proc = L.process(Tr.cfg(0))
    fd, xd = Pr.bank('disc')
    fh, xh = Pr.bank('held')
    out['bank_disc'], out['bank_held'] = check_bank(fd, xd, proc), check_bank(fh, xh, proc)
    # the two banks share every cell and differ in their fills
    for k in ('K', 'c', 'B', 'E'):
        assert (fd[k] == fh[k]).all()
    same = (xd == xh).all(-1).all(-1).float().mean().item()
    assert same < 0.01
    out['banks_identical_family_fraction'] = same

    # C, D from Delta_+/- equal the projections E[v m], E[g v m] over the bank (random float64 model)
    c = dict(Tr.cfg(0, r=8), init_eps=0.5)
    model = L.build(c).double()
    with torch.no_grad():
        m = Pr.margins(Pr.model_logits(model, xd), fd)
        ro = Pr.readout(m)
    v, g = torch.tensor(Pr.SIGN_V, dtype=m.dtype), torch.tensor(Pr.SIGN_G, dtype=m.dtype)
    e1, e2 = abs(ro['C'] - (v * m).mean()).item(), abs(ro['D'] - (g * v * m).mean()).item()
    assert e1 < 1e-12 and e2 < 1e-12
    out['projection_identity_err'] = max(e1, e2)

    # Bayes reference: Delta_+ = 2 log((1 - eps + eps/V) / (eps/V)), Delta_- = 0, so C = D = Delta_+ / 4
    by = Pr.bayes_CD(proc, fd, xd)
    lo = math.log((1 - proc.eps + proc.eps / Pr.V) / (proc.eps / Pr.V))
    assert abs(by['C'].item() - lo / 2) < 1e-9 and abs(by['D'].item() - lo / 2) < 1e-9
    out['bayes_C'], out['bayes_D'] = by['C'].item(), by['D'].item()

    # block pulse: the central difference of D_held along the block-restricted discovery grad C matches
    # <grad_b D_held, grad_b C_disc>; the pulse touches only the block's slice
    C0, D0, gC, gD, pid = Pu.grads(model, fd, xd)
    _, _, _, gDh, _ = Pu.grads(model, fh, xh)
    hn = 1e-4 / math.sqrt(sum((t ** 2).sum().item() for t in gC.values()))
    fdc = {}
    for b in (('A', 7), ('W1', 3), ('W3', 1), ('C',)):
        pred = (Pu.block_view(gDh, pid, model, b) * Pu.block_view(gC, pid, model, b)).sum().item()
        J = Pu.fd_response(model, b, gC, fh, xh, hn)
        fdc[Pu.name(b)] = dict(pred=pred, fd=J, rel=abs(J - pred) / max(abs(pred), 1e-30))
        assert fdc[Pu.name(b)]['rel'] < 1e-5, fdc
    out['fd_vs_product'] = fdc
    # products over all 31 blocks sum to <grad C, grad D> (the blocks partition the parameters)
    prod = Pu.products(model, gC, gD, pid)
    tot = sum(v['P'] for v in prod.values())
    full = sum((gC[k] * gD[k]).sum().item() for k in gC)
    assert len(prod) == 31 and abs(tot - full) < 1e-9 * max(1.0, abs(full))
    out['blocks_partition_err'] = abs(tot - full)
    # multilinearity (Euler): <theta_b, grad_b C> = C and <theta_b, grad_b D> = D for every block
    eu = max(max(abs(v['radC'] - C0), abs(v['radD'] - D0)) for v in prod.values())
    assert eu < 1e-10 * max(1.0, abs(C0)), eu
    out['euler_identity_err'] = eu
    before = {k: p.detach().clone() for k, p in model.named_parameters()}
    Pu.apply(model, ('W2', 1), gC, 1e-3)
    ch = {k: (p.detach() != before[k]) for k, p in model.named_parameters()}
    assert sum(t.sum().item() for k, t in ch.items() if k != 'W.1') == 0
    assert not ch['W.1'][[0, 2, 3]].any() and ch['W.1'][1].any()
    # nomination rule on a hand-made product table
    toy = {k: dict(P=0.0, s=0.0, normC=1.0, cls=Pu.size_class(b)) for b in Pu.all_blocks() for k in [Pu.name(b)]}
    toy['W2_1'].update(P=3.0), toy['W3_1'].update(P=-2.0), toy['W1_7'].update(P=0.5), toy['W1_3'].update(P=1e-4)
    toy['W3_0'].update(P=0.2), toy['W2_3'].update(P=-0.1), toy['A_7'].update(P=9.0, cls='leaf')
    assert Pu.nominate(toy)['nominated'] == 'A_7'
    toy['A_7'].update(P=0.0)
    nm = Pu.nominate(toy)
    assert nm['nominated'] == 'W2_1' and nm['control'] == 'W1_3', nm

    # branch resumption is exact: continuous 0 -> 20 equals 0 -> 10, save, load, 10 -> 20 (same batches, Adam, LR),
    # on the CPU and, when a GPU is present, on CUDA
    for dev in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
        c4 = Tr.cfg(0, r=4)
        torch.manual_seed(0)
        m1, p1 = L.build(c4).to(dev), L.process(c4).to(dev)
        o1, g1 = T.make_opt(m1.parameters(), 1e-3), torch.Generator(dev).manual_seed(5)
        with tempfile.TemporaryDirectory() as d:
            ck = Path(d) / 'ck.pt'
            Tr.advance(m1, o1, g1, p1, 0, 20, 1e-3, lambda s: s == 10 and Tr.save(ck, m1, o1, g1, c4, s, 1e-3))
            m2, o2, g2, _ = Tr.load(ck)
            Tr.advance(m2, o2, g2, L.process(c4).to(dev), 10, 20, 1e-3)
        err = max((a - b).abs().max().item() for a, b in zip(m1.parameters(), m2.parameters()))
        assert err == 0.0 and str(next(m2.parameters()).device).startswith(dev), (dev, err)
        out[f'branch_resume_max_abs_diff_{dev}'] = err

    # the CPU default reproduces the committed seed-0 regeneration bit for bit over its first 100 updates
    ref = HERE / 'results' / 'regen_s0.json'
    if ref.exists():
        rl = json.load(open(ref))['log']
        c0, lr = Tr.cfg(0), Tr.original_lr(0)
        torch.manual_seed(0)
        m0, p0 = L.build(c0).to('cpu'), L.process(c0).to('cpu')
        o0, g0 = T.make_opt(m0.parameters(), lr), torch.Generator('cpu').manual_seed(Tr.data_seed(0))
        lg = Tr.Logger(c0, device='cpu')
        Tr.advance(m0, o0, g0, p0, 0, 100, lr, lambda s: lg(m0, s))
        # Bitwise on the machine that produced regen_s0 (the coordinator). Another CPU's float32 kernels round
        # differently, so elsewhere the check allows a relative difference of 1e-5 and records the largest one.
        rel = 0.0
        for k in ('C', 'D', 'diag_loss', 'diag_acc'):
            a, b = lg.log[k], rl[k][:len(lg.log[k])]
            rel = max(rel, max(abs(x - y) / max(abs(y), 1e-3) for x, y in zip(a, b)))
        out['cpu_vs_regen_s0_first_100_max_rel_diff'] = rel
        out['cpu_matches_regen_s0_first_100_bitwise'] = rel == 0.0
        assert rel < 1e-5, ('CPU path differs from regen_s0 beyond float32 rounding', rel)

    dest = HERE.parent / 'followup' / 'results' / 'seq_checks.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    T.dump(dest, out)
    print(json.dumps(out, indent=1))
    print('all checks passed')


if __name__ == '__main__':
    main()
