"""Experiment 6 steps 2-4 on the regenerated retrieval tree checkpoints (train.py writes them first).

    python -m studies.induction_dynamics.seq.run nominate --seed 0   # step 2: products on discovery, nomination
    python -m studies.induction_dynamics.seq.run pulse --seed 0      # step 3: restricted pulses, held-out response
    python -m studies.induction_dynamics.seq.run branch --seed 0     # step 4: ordinary / nominated / control + training

Declared before any pulse (PLAN.md): the threshold D* = D_Bayes / 2 on the held-out bank; the branch checkpoints
(`branch_points`); the nomination rule (pulse.py); the step-4 pulse norm (`pulse_norm`); the horizon HORIZON.
`nominate` writes results/nomination_s<seed>.json, which is committed before `pulse` or `branch` is run.
Gradients, products and finite differences use a float64 copy of the float32 checkpoint; training stays float32."""
import argparse
import json
import math
from pathlib import Path

import torch

from studies.induction_dynamics.seq import probes as Pr
from studies.induction_dynamics.seq import pulse as Pu
from studies.induction_dynamics.seq import train as Tr
from studies.lang import common as L
from studies.rhm import train as T

HERE = Path(__file__).resolve().parent
HORIZON = 4000               # every branch trains to update 4000
STREAMS = (0, 1, 2)          # continuation minibatch streams, shared by the three arms
ALPHAS = (1e-1, 1e-2, 1e-3)  # step-3 pulse sizes, in units of the full-parameter norm of grad C_disc
DELTA_C = 0.25               # step-4 pulse: first-order change in discovery C of the nominated block (nats)


def d_star():
    """Selective-copying threshold: half the Bayes posterior's D on the held-out bank (log-odds scale)."""
    fam, x = Pr.bank('held')
    return Pr.bayes_CD(L.process(Tr.cfg(0)), fam, x)['D'].item() / 2


def branch_points(log, ds):
    """Three checkpoints from the ordinary (regenerated) run's held-out D, before any intervention: the last
    checkpoint >= 300 with D < 0.02 D_Bayes (copy plateau, onset not begun), and the first with D >= 0.25 D* and with
    D >= 0.5 D* (early and mid rise)."""
    D = dict(zip(log['step'], log['D']))
    ck = [s for s in Tr.CKPTS if s in D and s < HORIZON]
    rise = min(s for s in ck if s >= 300 and D[s] >= 0.04 * ds)  # 0.04 D* = 0.02 D_Bayes
    plateau = max([s for s in ck if 300 <= s < rise] or [300])
    early = min(s for s in ck if D[s] >= 0.25 * ds)
    mid = min(s for s in ck if D[s] >= 0.5 * ds)
    return sorted({plateau, early, mid})


def regen(seed):
    return json.load(open(HERE / 'results' / f'regen_s{seed}.json'))


def ckpt(seed, step):
    return Tr.OUT / f'retrieval_tree{Tr.R}_s{seed}' / f'ckpt_{step}.pt'


def model64(seed, step, device='cpu'):
    return Tr.load(ckpt(seed, step), device)[0].double()


def meta(device):
    """Device, dtypes and threads, recorded in every results file."""
    return dict(device=device, device_name=T.device_note(device), threads=torch.get_num_threads(),
                dtype_analysis='float64', dtype_training='float32', torch=torch.__version__)


def nominate(seed, device='cpu'):
    """Products <grad_b C_disc, grad_b D_disc> for all 31 blocks at every checkpoint (descriptive), and the nominated
    and control blocks at the branch checkpoints."""
    ds, rg = d_star(), regen(seed)
    pts = branch_points(rg['log'], ds)
    fd, xd = Pr.bank('disc')
    out = dict(seed=seed, d_star=ds, branch_points=pts, rule=Pu.__doc__, meta=meta(device), per_ckpt={})
    for s in rg['ckpts']:
        model = model64(seed, s, device)
        C, D, gC, gD, pid = Pu.grads(model, fd, xd)
        prod = Pu.products(model, gC, gD, pid)
        rec = dict(C=C, D=D, products=prod)
        if s in pts:
            rec['nomination'], rec['nomination_perp'] = Pu.nominate(prod), Pu.nominate(prod, 'P_perp')
        out['per_ckpt'][s] = rec
        print(s, f'C {C:.3f} D {D:.3f}', rec.get('nomination', {}).get('nominated', ''), flush=True)
    T.dump(HERE / 'results' / f'nomination_s{seed}.json', out)


def pulse(seed, device='cpu'):
    """Step 3 at each branch checkpoint: for every block, the held-out change in D under a common step along the
    block-restricted discovery grad C (central difference, three sizes) and under an equal-norm step, with the
    out-of-sample product <grad_b D_held, grad_b C_disc> computed afterwards for the derivative check."""
    nom = json.load(open(HERE / 'results' / f'nomination_s{seed}.json'))
    fd, xd = Pr.bank('disc')
    fh, xh = Pr.bank('held')
    out = dict(seed=seed, alphas=ALPHAS, meta=meta(device), per_ckpt={})
    for s in nom['branch_points']:
        model = model64(seed, s, device)
        _, _, gC, _, pid = Pu.grads(model, fd, xd)
        gnorm = math.sqrt(sum((t ** 2).sum().item() for t in gC.values()))
        rec = {}
        for b in Pu.all_blocks():
            nb = Pu.block_view(gC, pid, model, b).norm().item()
            unit = {k: v / nb for k, v in gC.items()} if nb > 0 else gC
            rec[Pu.name(b)] = dict(
                common={a: Pu.fd_response(model, b, gC, fh, xh, a / gnorm) for a in ALPHAS},
                equal_norm={a: Pu.fd_response(model, b, unit, fh, xh, a) for a in ALPHAS})
        _, _, _, gDh, _ = Pu.grads(model, fh, xh)  # held-out gradient only after the responses are saved above
        for b in Pu.all_blocks():
            rec[Pu.name(b)]['product_held_disc'] = (Pu.block_view(gDh, pid, model, b)
                                                    * Pu.block_view(gC, pid, model, b)).sum().item()
        out['per_ckpt'][s] = rec
        T.dump(HERE / 'results' / f'pulse_s{seed}.json', out)
        print('pulse done at', s, flush=True)


def pulse_norm(gC, pid, model, b):
    """Equal update norm for the step-4 pulses: eps = DELTA_C / ||grad_nominated C_disc||."""
    return DELTA_C / Pu.block_view(gC, pid, model, b).norm().item()


def branch(seed, streams=STREAMS, horizon=HORIZON, device='cpu'):
    """Step 4: from each branch checkpoint, ordinary training, nominated pulse + training and control pulse +
    training, each on the same continuation streams, with the Adam state and LR schedule carried over. Where the
    secondary rule (largest P_perp) names a block other than the primary nominee, it runs as a fourth arm
    'secondary' at the same update norm (PLAN.md section 8.2); if that block is the control block, the arm would be
    identical to the control arm, so it is recorded as an alias of it instead of being rerun."""
    nom = json.load(open(HERE / 'results' / f'nomination_s{seed}.json'))
    fd, xd = Pr.bank('disc')
    path = HERE / 'results' / f'branch_s{seed}.json'
    out = json.load(open(path)) if path.exists() else dict(seed=seed, d_star=nom['d_star'], horizon=horizon, runs={},
                                                           arms={})
    out.setdefault('meta', meta(device))
    for s in nom['branch_points']:
        rec = nom['per_ckpt'][str(s)]
        nm, n2 = rec['nomination'], rec['nomination_perp']
        m64 = model64(seed, s, device)
        _, _, gC, _, pid = Pu.grads(m64, fd, xd)
        byname = {Pu.name(b): b for b in Pu.CANDIDATES}
        eps = pulse_norm(gC, pid, m64, byname[nm['nominated'] or nm['control']])
        blocks = {'ordinary': None, 'nominated': nm['nominated'], 'control': nm['control']}
        sec = n2['nominated']
        if sec is not None and sec != nm['nominated']:
            blocks['secondary'] = sec
        alias = {'secondary': 'control'} if blocks.get('secondary') == nm['control'] else {}
        out['arms'][str(s)] = dict(blocks=blocks, eps=eps, alias=alias)
        arms = {}
        for arm, bn in blocks.items():
            if arm in alias or (arm != 'ordinary' and bn is None):
                continue
            if bn is None:
                arms[arm] = None
                continue
            b = byname[bn]
            unit = Pu.block_view(gC, pid, m64, b)
            unit = (unit / unit.norm()).float()

            def edit(model, b=b, unit=unit):
                p, idx = Pu.tensor(model, b)
                with torch.no_grad():
                    p[idx] += eps * unit
            arms[arm] = edit
        for j in streams:
            for arm, fn in arms.items():
                key = f'{s}_{arm}_stream{j}'
                if key in out['runs']:
                    continue
                pre, log = Tr.branch(ckpt(seed, s), horizon, stream=j, pulse=fn, device=device)
                out['runs'][key] = dict(step0=s, arm=arm, stream=j, block=blocks[arm], eps=eps if fn else 0.0,
                                        pre=pre, log=log)
                T.dump(path, out)
                print(key, f"D {pre['D']:.3f} -> {log['D'][0]:.3f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('nominate', 'pulse', 'branch'))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--threads', type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    dict(nominate=nominate, pulse=pulse, branch=branch)[a.step](a.seed, device=a.device)


if __name__ == '__main__':
    main()
