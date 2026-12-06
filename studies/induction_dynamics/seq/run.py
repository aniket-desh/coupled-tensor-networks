"""Experiment 6 steps 2-4 on the regenerated retrieval tree checkpoints (train.py writes them first).

    python -m studies.induction_dynamics.seq.run nominate --seed 0   # step 2: products on discovery, nomination
    python -m studies.induction_dynamics.seq.run pulse --seed 0      # step 3: restricted pulses, held-out response
    (step 4 branches: branch_run, driven by followup/seqrun.py; the first round's branch_s<seed>.json files came
    from the earlier run.branch, which kept all runs in one file and skipped existing keys without validation)

Declared before any pulse (PLAN.md): the threshold D* = D_Bayes / 2 on the held-out bank; the branch checkpoints
(`branch_points`); the nomination rule (pulse.py); the step-4 pulse norm (`pulse_norm`); the horizon HORIZON.
`nominate` writes results/nomination_s<seed>.json, which is committed before `pulse` or `branch` is run.
Gradients, products and finite differences use a float64 copy of the float32 checkpoint; training stays float32."""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from studies.induction_dynamics.seq import probes as Pr
from studies.induction_dynamics.seq import protocol as Pt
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


ONLINE_C, ONLINE_D = 1.0, 0.02  # online plateau rule (follow-up): copy learned (C >= 1.0), onset begun (D >= 0.02)


def branch_rule(log, ds, rule='historical', horizon=HORIZON):
    """Branch checkpoints from the ordinary run's held-out log, with an explicit outcome for each stage.

    Returns dict(rule, plateau, early, mid, status) where a missing stage is None and status[stage] says why
    ('ok', 'stage not reached by the horizon', 'plateau unavailable: ...'). Nothing is substituted.

    rise   = first checkpoint >= 300 with D >= 0.04 D* (= 0.02 D_Bayes).
    plateau, rule 'historical' (first round, PLAN.md section 3): the last checkpoint >= 300 before `rise`. It looks
             ahead to a later crossing, so it can only be applied after the run. Unavailable if no checkpoint
             >= 300 precedes the rise; not reached if D never rises.
    plateau, rule 'online' (follow-up, prospective): the first checkpoint >= 300 with C >= ONLINE_C and
             D >= ONLINE_D, decided at that checkpoint from its own C, D. Unavailable if D there is already
             >= 0.04 D* (the run skipped the plateau between checkpoints).
    early, mid = first checkpoint with D >= 0.25 D* and >= 0.5 D* (online as they stand)."""
    D, C = dict(zip(log['step'], log['D'])), dict(zip(log['step'], log['C']))
    ck = [s for s in Tr.CKPTS if s in D and s < horizon]
    st = {}
    rise = next((s for s in ck if s >= 300 and D[s] >= 0.04 * ds), None)
    if rule == 'historical':
        pre = [s for s in ck if 300 <= s < rise] if rise is not None else []
        plateau = max(pre) if pre else None
        st['plateau'] = ('ok' if pre else 'stage not reached by the horizon' if rise is None
                         else f'plateau unavailable: no checkpoint >= 300 before the rise at {rise}')
    elif rule == 'online':
        first = next((s for s in ck if s >= 300 and C[s] >= ONLINE_C and D[s] >= ONLINE_D), None)
        plateau = first if first is not None and D[first] < 0.04 * ds else None
        st['plateau'] = ('stage not reached by the horizon' if first is None else 'ok' if plateau is not None
                         else f'plateau unavailable: D = {D[first]:.4f} >= 0.04 D* at the first qualifying '
                              f'checkpoint {first}')
    else:
        raise ValueError(rule)
    out = dict(rule=rule, plateau=plateau)
    for k, f in (('early', 0.25), ('mid', 0.5)):
        out[k] = next((s for s in ck if D[s] >= f * ds), None)
        st[k] = 'ok' if out[k] is not None else 'stage not reached by the horizon'
    out['status'] = st
    return out


def branch_points(log, ds, rule='historical'):
    """The available branch checkpoints, sorted and de-duplicated (stages that were not reached are left out;
    branch_rule keeps their status)."""
    r = branch_rule(log, ds, rule)
    return sorted({r[k] for k in ('plateau', 'early', 'mid') if r[k] is not None})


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


def nominate(seed, device='cpu', rule='historical', regen_path=None, out_path=None):
    """Products <grad_b C_disc, grad_b D_disc> for all 31 blocks at every checkpoint (descriptive), and the nominated
    and control blocks at the branch checkpoints."""
    ds = d_star()
    rg = json.load(open(regen_path)) if regen_path else regen(seed)
    br = branch_rule(rg['log'], ds, rule)
    pts = branch_points(rg['log'], ds, rule)
    fd, xd = Pr.bank('disc')
    out = dict(seed=seed, d_star=ds, branch_points=pts, branch_rule=br, rule=Pu.__doc__, meta=meta(device),
               per_ckpt={})
    for s in rg['ckpts']:
        model = model64(seed, s, device)
        C, D, gC, gD, pid = Pu.grads(model, fd, xd)
        prod = Pu.products(model, gC, gD, pid)
        rec = dict(C=C, D=D, products=prod)
        if s in pts:
            rec['nomination'], rec['nomination_perp'] = Pu.nominate(prod), Pu.nominate(prod, 'P_perp')
            rec['nomination_all_blocks'] = Pu.nominate_all(prod)  # the frozen follow-up rule
        out['per_ckpt'][s] = rec
        print(s, f'C {C:.3f} D {D:.3f}', rec.get('nomination', {}).get('nominated', ''), flush=True)
    out_path = Path(out_path) if out_path else HERE / 'results' / f'nomination_s{seed}.json'
    assert not out_path.exists(), f'{out_path} exists; nominations are not overwritten'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    T.dump(out_path, out)


def pulse(seed, device='cpu', nom_path=None, out_path=None):
    """Step 3 at each branch checkpoint: for every block, the held-out change in D under a common step along the
    block-restricted discovery grad C (central difference, three sizes) and under an equal-norm step, with the
    out-of-sample product <grad_b D_held, grad_b C_disc> computed afterwards for the derivative check."""
    nom = json.load(open(nom_path or HERE / 'results' / f'nomination_s{seed}.json'))
    out_path = Path(out_path or HERE / 'results' / f'pulse_s{seed}.json')
    assert not out_path.exists(), f'{out_path} exists; step-3 records are not overwritten'
    out_path.parent.mkdir(parents=True, exist_ok=True)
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
        T.dump(out_path, out)
        print('pulse done at', s, flush=True)


def pulse_norm(gC, pid, model, b):
    """Equal update norm for the step-4 pulses: eps = DELTA_C / ||grad_nominated C_disc||."""
    return DELTA_C / Pu.block_view(gC, pid, model, b).norm().item()


ARMS_REPLICATION = ('ordinary', 'nominated', 'control', 'secondary')


def arm_recipes(nom_rec, arms):
    """{arm: recipe or None (ordinary)} at one branch checkpoint, from its nomination record. A recipe is
    dict(block, kind, scale[, updates, every]); every pulse has norm scale x eps (pulse_norm of the nominee).
      nominated   grad_C along the registered nominee (largest P_b among the 11 candidates)
      control     grad_C along the registered control (equal norm)
      secondary   grad_C along the P_perp nominee, only if it differs from nominee and control (PLAN.md 8.2)
      all_blocks  grad_C along the frozen all-block nominee, only if it differs from the arms above (follow-up)
      sham        a direction in the nominee's block orthogonal to grad_b C_disc and grad_b D_disc (follow-up)
      gain        only when the nominee is the blank leaf A_15: its active row A[15, blank] scaled along itself
      dose4       grad_C along the nominee at 4 eps (new condition)
      sustained   4 eps spread over the first 200 updates along the current grad_b C_disc, re-evaluated every 10
                  updates (added copy supervision; new condition)
    Arms whose block is undefined at this checkpoint are left out and listed under '_skipped'."""
    nm, n2 = nom_rec['nomination'], nom_rec['nomination_perp']
    na = (nom_rec.get('nomination_all_blocks') or {}).get('nominated')
    nb, cb, sb = nm['nominated'], nm['control'], n2['nominated']
    out, skipped = {}, {}
    for arm in arms:
        if arm == 'ordinary':
            out[arm] = None
        elif arm == 'control':
            out[arm] = dict(block=cb, kind='grad_C', scale=1)
        elif nb is None:
            skipped[arm] = 'no positive block'
        elif arm == 'nominated':
            out[arm] = dict(block=nb, kind='grad_C', scale=1)
        elif arm == 'secondary':
            if sb is not None and sb not in (nb, cb):
                out[arm] = dict(block=sb, kind='grad_C', scale=1)
            else:
                skipped[arm] = f'P_perp nominee {sb} is the nominee or the control'
        elif arm == 'all_blocks':
            if na is not None and na not in (nb, cb, sb):
                out[arm] = dict(block=na, kind='grad_C', scale=1)
            else:
                skipped[arm] = f'all-block nominee {na} already has an arm'
        elif arm == 'sham':
            out[arm] = dict(block=nb, kind='sham', scale=1)
        elif arm == 'sham_qr':  # stage 3: QR-orthogonal, and on A_15 restricted to the blank row
            out['sham'] = dict(block=nb, kind='sham', scale=1, qr=True, row=Pr.V if nb == 'A_15' else None)
        elif arm == 'gain':
            if nb == 'A_15':
                out[arm] = dict(block=nb, kind='gain', scale=1)
            else:
                skipped[arm] = f'nominee {nb} is not the blank leaf'
        elif arm == 'dose4':
            out[arm] = dict(block=nb, kind='grad_C', scale=4)
        elif arm == 'sustained':
            out[arm] = dict(block=nb, kind='sustained', scale=4, updates=200, every=10)
        else:
            raise ValueError(arm)
    out['_skipped'] = skipped
    return out


BYNAME = {Pu.name(b): b for b in Pu.all_blocks()}


def unit_grad(gC, pid, model, block):
    g = Pu.block_view(gC, pid, model, BYNAME[block])
    return g / g.norm()


def direction(recipe, m64, gC, gD, pid, seed, step0):
    """Unit direction (float64, block-shaped) of a one-shot pulse."""
    b = BYNAME[recipe['block']]
    if recipe['kind'] == 'grad_C':
        return unit_grad(gC, pid, m64, recipe['block'])
    if recipe['kind'] == 'sham':
        g = torch.Generator().manual_seed(1_000_003 * seed + step0)
        shape = Pu.block_view(gC, pid, m64, b).shape
        v = torch.randn(shape, generator=g, dtype=torch.float64)
        if recipe.get('row') is not None:  # the blank leaf: only its active row is ever used by an input
            mask = torch.zeros(shape, dtype=torch.float64)
            mask[recipe['row']] = 1.0
            v = v * mask
        if recipe.get('qr'):  # stage 3: exactly orthogonal to span{grad_b C, grad_b D}
            G = torch.stack([Pu.block_view(gC, pid, m64, b).reshape(-1), Pu.block_view(gD, pid, m64, b).reshape(-1)], 1)
            Q, _ = torch.linalg.qr(G)
            v = (v.reshape(-1) - Q @ (Q.T @ v.reshape(-1))).reshape(shape)
            if recipe.get('row') is not None:
                v = v * mask  # remove round-off the projection leaves in rows no input uses
        else:  # stage 2a pilot: sequential Gram-Schmidt against each gradient (not mutually orthogonal)
            for w in (Pu.block_view(gC, pid, m64, b), Pu.block_view(gD, pid, m64, b)):
                w = w / w.norm()
                v = v - (v * w).sum() * w
        return v / v.norm()
    if recipe['kind'] == 'gain':
        p, idx = Pu.tensor(m64, b)
        row = p[idx].detach()[Pr.V]  # the blank token's row: the only row of A_15 any input uses
        d = torch.zeros_like(p[idx])
        d[Pr.V] = row / row.norm()
        return d
    raise ValueError(recipe['kind'])


def branch_run(proto, seed, step0, arm, recipe, stream, eps, horizon, optimizer, log_spec, device='cpu',
               ckpt_path=None, fd_xd=None):
    """One branch: load the checkpoint at step0, apply the arm's pulse, continue with `optimizer`
    (dict(name='adam') resumes the saved Adam state and LR schedule; dict(name='sgd', lr=...) is plain SGD at a
    constant LR from the same weights), and save to the protocol. Skips only a valid cached run."""
    ckpt_path = Path(ckpt_path or ckpt(seed, step0))
    sha = protocol_sha(ckpt_path)
    run_spec = dict(seed=seed, step0=step0, arm=arm, stream=stream, optimizer=optimizer['name'],
                    lr=optimizer.get('lr'), recipe=recipe, eps=float(f'{eps:.10g}'), horizon=horizon,
                    dense=[list(w) for w in log_spec.get('dense', ())], refine=log_spec.get('refine'))
    c = Tr.cfg(seed)
    lg = Tr.Logger(c, log_spec['every'], log_spec['diag_every'], device, log_spec.get('dense', ()),
                   log_spec.get('banks', ()), log_spec.get('bank_every'), log_spec.get('refine'))
    max_ref = log_spec['refine'][1] - 1 if log_spec.get('refine') else 0
    if proto.cached(run_spec, sha, lg.steps(step0, horizon), max_ref) is not None:
        return 'cached'
    t0 = time.time()
    model, opt, gen, ck = Tr.load(ckpt_path, device)
    assert ck['step'] == step0, (ck['step'], step0)
    device = str(next(model.parameters()).device)
    if stream:
        gen = torch.Generator(device).manual_seed(Tr.data_seed(seed) + 100 * stream)
    lr_fn = None
    if optimizer['name'] == 'sgd':
        opt = torch.optim.SGD(model.parameters(), lr=optimizer['lr'])
        lr_fn = lambda s: optimizer['lr']
    else:
        assert optimizer['name'] == 'adam'
    with torch.no_grad():
        pre = {k: v.item() for k, v in Pr.CD(model, lg.fam, lg.x).items() if k in ('C', 'D')}
    post, edit_norm = None, 0.0
    if recipe is not None:
        fd, xd = fd_xd or Pr.bank('disc')
        m64 = Tr.load(ckpt_path, device)[0].double()
        _, _, gC, gD, pid = Pu.grads(m64, fd, xd)
        if recipe['kind'] == 'sustained':
            b, xs = BYNAME[recipe['block']], xd.to(device)
            per = recipe['scale'] * eps / recipe['updates']
            state = {}

            def post(model, s):
                if s >= step0 + recipe['updates']:
                    return
                if (s - step0) % recipe['every'] == 0:
                    pid32 = {id(p): k for k, p in model.named_parameters()}
                    _, _, g32, _, _ = Pu.grads(model, fd, xs)
                    g = Pu.block_view(g32, pid32, model, b).detach()
                    state['u'] = g / g.norm()
                p, idx = Pu.tensor(model, b)
                with torch.no_grad():
                    p[idx] += per * state['u']
                state['norm'] = state.get('norm', 0.0) + per
            edit_norm = recipe['scale'] * eps
        else:
            u = direction(recipe, m64, gC, gD, pid, seed, step0).float().to(device)
            p, idx = Pu.tensor(model, BYNAME[recipe['block']])
            with torch.no_grad():
                p[idx] += recipe['scale'] * eps * u
            edit_norm = recipe['scale'] * eps
    Tr.advance(model, opt, gen, L.process(c).to(device), step0, horizon, ck['lr'], lambda s: lg(model, s),
               lr_fn=lr_fn, post_step=post)
    proto.save(run_spec, dict(pre=pre, log=lg.log, ckpt_sha256=sha, edit_norm=edit_norm, meta=meta(device),
                              seconds=time.time() - t0))
    return 'ran'


_SHA = {}


def protocol_sha(path):
    k = str(path)
    if k not in _SHA:
        _SHA[k] = Pt.sha256(path)
    return _SHA[k]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('nominate', 'pulse'))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--threads', type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    dict(nominate=nominate, pulse=pulse)[a.step](a.seed, device=a.device)


if __name__ == '__main__':
    main()
