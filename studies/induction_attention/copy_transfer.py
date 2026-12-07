"""Copy-specific transfer test (copy_transfer/BRIEF.md part 2): does learning to copy accelerate later induction in the
ordinary two-layer attention model? Usage (repository root):

    python -m studies.induction_attention.copy_transfer checks              # decomposition and update verification
    python -m studies.induction_attention.copy_transfer trunk --seeds 0-9   # dense early trunks from initialization
    python -m studies.induction_attention.copy_transfer measure --seeds 0-9 # per-group copy terms at the branch point
    python -m studies.induction_attention.copy_transfer arms --spec FILE --jobs 30   # the three arms (worker)

Model, task, optimizer and time are pilot 2's (tf.py, pilot2.py): attn2, init 1, plain SGD at lr 0.1, batch 128 of fresh
prompts from tf.sample(exch=True) seeded by seed * 1000 + 1, t = lr * step.

The copy term. On a balanced bank (whole families of the four value assignments, tf2.exch_bank) X = v_m + v_o and
Z = v_m - v_o satisfy E[X^2] = E[Z^2] = 2 and E[XZ] = 0 exactly, so with C = E[XF]/2, D = E[ZF]/2 and
r = F - C X - D Z the half-MSE is exactly L = (C - 1/2)^2 + (D - 1/2)^2 + R, R = E[r^2]/2, and
    -grad L = 2 e_C grad C + 2 e_D grad D - grad R,     e = (1/2, 1/2) - (C, D).
The copy term's contribution to the gradient-flow update of parameter group b is u_{C,b} = 2 e_C grad_b C.

The arms, forked from one checkpoint with the trunk's data-stream state restored, so every arm sees the same minibatches:
  ordinary  theta <- theta - lr g_batch                                (replays the trunk)
  sub       in group b during the window: theta_b <- theta_b - lr (g_batch,b + u_{C,b})
  sham      in group b during the window: theta_b <- theta_b - lr (g_batch,b + s_b), |s_b| = |u_{C,b}|,
            s_b orthogonal to grad_b C and grad_b D
At every window step u_{C,b}, grad_b C and grad_b D are computed on the fixed intervention bank (dev: seed 4141, fresh:
5151; 256 layouts x 8 prompts), not on the minibatch, because only a balanced bank makes the decomposition exact. So the
sub arm's update in expectation over minibatches is the gradient-flow update with the bank's copy term removed from b.
The sham direction is one Gaussian vector per run (generator seed 7000 + model seed), re-orthogonalized at every step
against the current grad_b C and grad_b D and rescaled to |u_{C,b}|, so its displacement accumulates coherently over the
window as the copy subtraction does.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import tf, tf2
from .pilot import scale_init

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
CT = HERE / 'copy_transfer'
RUNS = ROOT / 'runs' / 'induction_attention' / 'copy_transfer'
MODEL, LR, INIT, BATCH = 'attn2', 0.1, 1.0, 128
# selection 2121 is pilot 2's (C, D readout of the development seeds); 4141 and 5151 are new (intervention banks for the
# development and fresh seeds); 5252 is the new evaluation bank for the fresh seeds. 3131 (freeze test) and 303
# (pilot 1) are not used.
BANK_SEEDS = dict(selection=2121, interv_dev=4141, interv_fresh=5151, eval_fresh=5252)
N_LAYOUTS = dict(selection=1024, interv_dev=256, interv_fresh=256, eval_fresh=1024)
DEV_SEEDS, FRESH_SEEDS = list(range(10)), list(range(200, 220))
D_STAR = 0.05
GROUPS = dict(layer1=('WQ.0', 'WK.0', 'WV.0', 'WO.0'), final_qk=('WQ.1', 'WK.1'), final_vo=('WV.1', 'WO.1'),
              emb_readout=('E', 'P', 'U'))


def bank(name, device='cpu'):
    assert name in BANK_SEEDS
    return tf2.exch_bank(N_LAYOUTS[name], torch.Generator().manual_seed(BANK_SEEDS[name]))


def build(seed):
    m = tf.build(MODEL, seed)
    scale_init(m, INIT)
    return m


def in_group(name, group):
    return name in GROUPS[group]


# ------------------------------------------------------------------ the copy term on a balanced bank
def cd_grads(model, bnk):
    """C, D, L on the bank and their gradients (tuples aligned with model.named_parameters())."""
    params = [p for _, p in model.named_parameters()]
    X, Z = bnk['vm'] + bnk['vo'], bnk['vm'] - bnk['vo']
    F = model(bnk['toks'])
    C, D = (X * F).mean() / 2, (Z * F).mean() / 2
    L = 0.5 * ((F - bnk['vm']) ** 2).mean()
    gC = torch.autograd.grad(C, params, retain_graph=True)
    gD = torch.autograd.grad(D, params, retain_graph=True)
    gL = torch.autograd.grad(L, params)
    return dict(C=C.item(), D=D.item(), L=L.item(), gC=gC, gD=gD, gL=gL)


def decomposition(model, bnk):
    """Numerical check of L = (C - 1/2)^2 + (D - 1/2)^2 + R and of -grad L = 2 e_C grad C + 2 e_D grad D - grad R on
    the bank, with grad R taken by autograd through r = F - C X - D Z (C and D as functions of the weights)."""
    params = [p for _, p in model.named_parameters()]
    X, Z = bnk['vm'] + bnk['vo'], bnk['vm'] - bnk['vo']
    F = model(bnk['toks'])
    C, D = (X * F).mean() / 2, (Z * F).mean() / 2
    r = F - C * X - D * Z
    R = 0.5 * (r ** 2).mean()
    L = 0.5 * ((F - bnk['vm']) ** 2).mean()
    gL = torch.autograd.grad(L, params, retain_graph=True)
    gC = torch.autograd.grad(C, params, retain_graph=True)
    gD = torch.autograd.grad(D, params, retain_graph=True)
    gR = torch.autograd.grad(R, params)
    eC, eD = 0.5 - C.item(), 0.5 - D.item()
    err = max((a + 2 * eC * c + 2 * eD * d - g).abs().max().item() for a, c, d, g in zip(gL, gC, gD, gR))
    scale = max(a.abs().max().item() for a in gL)
    return dict(C=C.item(), D=D.item(), L=L.item(), L_decomposed=(eC ** 2 + eD ** 2 + R).item(),
                L_abs_err=abs(L.item() - (eC ** 2 + eD ** 2 + R.item())), mean_Xr=(X * r).mean().item(),
                mean_Zr=(Z * r).mean().item(), mean_XZ=(X * Z).mean().item(), grad_abs_err=err, grad_scale=scale)


def group_terms(model, bnk, cd=None):
    """Per coarse group b at the current weights, all on the bank: |u_{C,b}|, the copy rate it supplies
    <grad_b C, u_{C,b}>, the immediate response of D <grad_b D, u_{C,b}>, the gradient-flow rate of D through b
    -<grad_b D, grad_b L>, and |grad_b D|^2."""
    cd = cd or cd_grads(model, bnk)
    eC = 0.5 - cd['C']
    out = {}
    for b in GROUPS:
        sel = [i for i, (n, _) in enumerate(model.named_parameters()) if in_group(n, b)]
        dot = lambda x, y: sum((x[i] * y[i]).sum().item() for i in sel)
        gCgC, gDgC = dot(cd['gC'], cd['gC']), dot(cd['gD'], cd['gC'])
        out[b] = dict(u_norm=2 * abs(eC) * math.sqrt(gCgC), copy_rate=2 * eC * gCgC, J1=2 * eC * gDgC,
                      dDdt=-dot(cd['gD'], cd['gL']), gD2=dot(cd['gD'], cd['gD']), cos_CD=gDgC / math.sqrt(
                          gCgC * dot(cd['gD'], cd['gD']) + 1e-300))
    return dict(C=cd['C'], D=cd['D'], L=cd['L'], eC=eC, groups=out)


def learnability(model, bnk):
    """How fast D can be learned at these weights: the matching head's gain g = sigma_1(dD/dM)/sqrt(d_h) (tf.gain),
    |grad D|^2 in total and in the final Q/K (the matching head's score factors, the TTN's private induction
    factors), and the gradient-flow rate dD/dt = -<grad D, grad L>."""
    g = tf.gain(model, bnk)['g']
    cd = cd_grads(model, bnk)
    names = [n for n, _ in model.named_parameters()]
    gD2 = sum((a * a).sum().item() for a in cd['gD'])
    gD2_qk = sum((a * a).sum().item() for n, a in zip(names, cd['gD']) if in_group(n, 'final_qk'))
    dDdt = -sum((a * b).sum().item() for a, b in zip(cd['gD'], cd['gL']))
    return dict(g=g, gD2=gD2, gD2_qk=gD2_qk, dDdt=dDdt, C=cd['C'], D=cd['D'])


def transfer(model, bnk, h=1.0):
    """Does a copy update in group b change how fast D is learned afterwards? For each group, move the weights by
    +-h u_{C,b} (h time units of the copy flow through b alone) and take the symmetric difference of the learnability
    quantities, per unit time. Also the D change itself (first order: the immediate response J1)."""
    cd = cd_grads(model, bnk)
    eC = 0.5 - cd['C']
    base = learnability(model, bnk)
    params = [p for _, p in model.named_parameters()]
    names = [n for n, _ in model.named_parameters()]
    saved = [p.detach().clone() for p in params]
    out = dict(base=base)
    for b in GROUPS:
        res = []
        for sgn in (1, -1):
            with torch.no_grad():
                for n, p, s, c in zip(names, params, saved, cd['gC']):
                    p.copy_(s + sgn * h * 2 * eC * c if in_group(n, b) else s)
            res.append(learnability(model, bnk))
        with torch.no_grad():
            for p, s in zip(params, saved):
                p.copy_(s)
        out[b] = {k: (res[0][k] - res[1][k]) / (2 * h) for k in base}
    return out


# ------------------------------------------------------------------ training
def readout(model, banks):
    r = {}
    for k, bnk in banks.items():
        with torch.no_grad():
            F = model(bnk['toks'])
        cd = tf.CD(F, bnk, group=8)
        r[f'{k}_C'], r[f'{k}_D'], r[f'{k}_D_se'] = cd['C'], cd['D'], cd['D_se']
    return r


def trunk(seed, t_max=60.0, log_every=10, out=None, interv='interv_dev', score='selection', stop_at_branch=False):
    """Train from initialization to t_max, logging C, D on the intervention and scoring banks every log_every steps
    and checkpointing (weights and data-stream state) at every log. stop_at_branch: stop at the first log where the
    online rule (branch_point) fires, so nothing trains past the branch point (fresh seeds); a trunk that reaches t_max
    without firing writes 'untriggered'."""
    out = Path(out or RUNS / 'trunks' / f's{seed}')
    out.mkdir(parents=True, exist_ok=True)
    model = build(seed)
    gen = torch.Generator().manual_seed(seed * 1000 + 1)
    banks = {'int': bank(interv), 'sel': bank(score)}
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    steps = int(round(t_max / LR))
    json.dump(dict(seed=seed, model=MODEL, lr=LR, init=INIT, batch=BATCH, t_max=t_max, log_every=log_every,
                   train_gen_seed=seed * 1000 + 1, banks={'int': interv, 'sel': score}), open(out / 'meta.json', 'w'))
    log = open(out / 'log.jsonl', 'w')
    rows = []
    for step in range(steps + 1):
        if step % log_every == 0:
            rows.append(dict(step=step, t=LR * step, **readout(model, banks)))
            log.write(json.dumps(rows[-1]) + '\n')
            log.flush()
            torch.save(dict(model=model.state_dict(), step=step, gen=gen.get_state()), out / f'ckpt_{step}.pt')
            if stop_at_branch and branch_point(rows) is not None:
                (out / 'trigger').write_text(str(step))
                break
        if step == steps:
            if stop_at_branch:
                (out / 'untriggered').write_text(str(step))
            break
        b = tf.sample(BATCH, gen, exch=True)
        opt.zero_grad()
        tf.loss_fn(model, b).backward()
        opt.step()
    log.close()
    return out


def sham_direction(model, group, seed):
    g = torch.Generator().manual_seed(7000 + seed)
    return [torch.randn(p.shape, generator=g, dtype=p.dtype) if in_group(n, group) else None
            for n, p in model.named_parameters()]


def modification(model, mode, group, bnk, sham_dir):
    """The vector added to the minibatch gradient in group b during the window (zero elsewhere): u_{C,b} for 'sub',
    s_b for 'sham' (Gram-Schmidt of the fixed random direction against grad_b C and grad_b D, rescaled to |u_{C,b}|).
    Returns the per-parameter list (None outside b) and diagnostics."""
    cd = cd_grads(model, bnk)
    eC = 0.5 - cd['C']
    names = [n for n, _ in model.named_parameters()]
    idx = [i for i, n in enumerate(names) if in_group(n, group)]
    flat = lambda xs: torch.cat([xs[i].reshape(-1) for i in idx])
    gC, gD = flat(cd['gC']), flat(cd['gD'])
    u = 2 * eC * gC
    if mode == 'sub':
        v = u
    else:
        q1 = gC / gC.norm()
        q2 = gD - (gD @ q1) * q1
        q2 = q2 / q2.norm()
        s = flat(sham_dir)
        s = s - (s @ q1) * q1
        s = s - (s @ q2) * q2
        v = s * (u.norm() / s.norm())
    diag = dict(C=cd['C'], D=cd['D'], u_norm=u.norm().item(), v_norm=v.norm().item(),
                v_dot_gC=(v @ gC).item() / (v.norm() * gC.norm()).item(),
                v_dot_gD=(v @ gD).item() / (v.norm() * gD.norm()).item(), J1=(gD @ u).item())
    mod, k = [None] * len(names), 0
    for i in idx:
        n = cd['gC'][i].numel()
        mod[i] = v[k:k + n].view_as(cd['gC'][i])
        k += n
    return mod, diag


def arm(seed, start, mode, group, window, horizon, out, interv, scores, stop_D=0.1, stop_logs=5,
        dense_until=100.0, gain_every=50.0):
    """One arm from checkpoint `start` (its data-stream state restored, so arms of one seed see the same minibatches).
    mode in ('ordinary', 'sub', 'sham'); window = (t_a, t_b) in time units for the modification. Logs C, D on the
    scoring banks every 10 steps until t0 + dense_until and every 100 steps after, the learnability quantities on the
    intervention bank every gain_every time units and at the window's end, and the modification diagnostics at every
    10th window step. Stops at the horizon or once D >= stop_D on the first scoring bank has held for stop_logs logs."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = build(seed)
    ck = torch.load(start)
    model.load_state_dict(ck['model'])
    gen = torch.Generator().manual_seed(0)
    gen.set_state(ck['gen'])
    step0 = ck['step']
    t0 = LR * step0
    bi = bank(interv)
    sb = {k: bank(k) for k in scores}
    sham_dir = sham_direction(model, group, seed) if mode == 'sham' else None
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    params = [p for _, p in model.named_parameters()]
    json.dump(dict(seed=seed, start=str(start), step0=step0, t0=t0, mode=mode, group=group, window=window,
                   horizon=horizon, interv=interv, scores=scores, stop=f'{scores[0]} D >= {stop_D} for {stop_logs} logs'),
              open(out / 'meta.json', 'w'))
    log, dlog = open(out / 'log.jsonl', 'w'), open(out / 'mod.jsonl', 'w')
    above, wall = 0, time.time()
    steps = int(round(horizon / LR))
    next_gain = t0
    for step in range(step0, steps + 1):
        t = LR * step
        dense = t < t0 + dense_until
        if step % (10 if dense else 100) == 0:
            rec = dict(step=step, t=t, **readout(model, sb))
            if t >= next_gain - 1e-9 or abs(t - window[1]) < 1e-9:
                rec.update({f'int_{k}': v for k, v in learnability(model, bi).items()})
                if t >= next_gain - 1e-9:
                    next_gain += gain_every
            rec['wall'] = time.time() - wall
            log.write(json.dumps(rec) + '\n')
            log.flush()
            if not math.isfinite(rec[f'{scores[0]}_D']):
                (out / 'diverged').write_text(str(step))
                break
            above = above + 1 if rec[f'{scores[0]}_D'] >= stop_D else 0
            if above >= stop_logs:
                break
        if step == steps:
            break
        b = tf.sample(BATCH, gen, exch=True)
        opt.zero_grad()
        tf.loss_fn(model, b).backward()
        if mode != 'ordinary' and window[0] - 1e-9 <= t < window[1] - 1e-9:
            mod, diag = modification(model, mode, group, bi, sham_dir)
            with torch.no_grad():
                for p, v in zip(params, mod):
                    if v is not None:
                        p.grad += v
            if (step - step0) % 10 == 0:
                dlog.write(json.dumps(dict(step=step, t=t, **diag)) + '\n')
                dlog.flush()
        opt.step()
    log.close()
    dlog.close()
    (out / 'done').write_text(str(step))
    return out


def _arm_job(spec):
    torch.set_num_threads(1)
    try:
        arm(**spec)
    except Exception as e:
        Path(spec['out']).mkdir(parents=True, exist_ok=True)
        (Path(spec['out']) / 'failed').write_text(repr(e))
    prog = os.environ.get('ORCH_PROGRESS')
    if prog:
        root = Path(spec['out']).parent
        Path(prog).write_text(f"{len(list(root.glob('*/done')))} arms finished\n")


def run_arms(spec_file, jobs, root):
    """spec_file: json with 'branches' [{seed, start (checkpoint path relative to the repo root), t0}], 'group',
    'window_length', 'horizon', 'interv', 'scores'. One process per arm."""
    from multiprocessing import get_context
    S = json.load(open(spec_file))
    root = Path(root)
    work = []
    for b in S['branches']:
        for mode in ('ordinary', 'sub', 'sham'):
            work.append(dict(seed=b['seed'], start=str(ROOT / b['start']), mode=mode, group=S['group'],
                             window=(b['t0'], b['t0'] + S['window_length']), horizon=S['horizon'],
                             out=str(root / f"s{b['seed']}_{mode}"), interv=S['interv'], scores=S['scores']))
    work.sort(key=lambda w: w['mode'] == 'ordinary')  # the slower modified arms first
    with get_context('spawn').Pool(jobs) as p:
        p.map(_arm_job, work, chunksize=1)


# ------------------------------------------------------------------ branch rule and development measurements
C_BRANCH = 0.25


def branch_point(rows, key='int_C', dkey='sel_D'):
    """The online checkpoint rule, in quantities logged up to the checkpoint: the first log (every 10 steps) at which C
    on the intervention bank has reached C_BRANCH = 0.25 (half the balanced optimum 0.5), has risen at each of the two
    previous logs (C still rising), and D on the scoring bank is below D* = 0.05. Returns the row or None."""
    for i in range(2, len(rows)):
        c = [rows[j][key] for j in (i - 2, i - 1, i)]
        if c[2] >= C_BRANCH and c[0] < c[1] < c[2] and rows[i][dkey] < D_STAR:
            return rows[i]
    return None


def measure(seeds, root=None, offsets=(0.0, 5.0, 10.0, 20.0, 40.0), interv='interv_dev'):
    """At each seed's branch checkpoint and at fixed offsets after it (ordinary trunk), on the intervention bank: the
    decomposition check, the per-group copy terms (group_terms) and the transfer derivatives (transfer)."""
    root = Path(root or RUNS / 'trunks')
    bi = bank(interv)
    out = {}
    for s in seeds:
        rows = [json.loads(l) for l in open(root / f's{s}' / 'log.jsonl')]
        bp = branch_point(rows)
        rec = dict(branch=bp, at={})
        if bp is not None:
            for off in offsets:
                step = bp['step'] + int(round(off / LR))
                f = root / f's{s}' / f'ckpt_{step}.pt'
                if not f.exists():
                    continue
                m = build(s)
                m.load_state_dict(torch.load(f)['model'])
                rec['at'][f'{off:g}'] = dict(step=step, t=LR * step, decomposition=decomposition(m, bi),
                                             terms=group_terms(m, bi), transfer=transfer(m, bi))
        out[s] = rec
        print(s, json.dumps(bp), flush=True)
    return out


def summarize_measure(files, out):
    """Merge measure_*.json files and tabulate, per group at each offset after the branch point, the median and range
    over seeds of: the copy rate the group supplies, the immediate response J1 = <grad_b D, u_{C,b}>, its value
    relative to the group's gradient-flow rate of D, and the transfer (1/g) dg/dh per unit time of the group's copy
    flow, also per unit of copy rate supplied."""
    M = {}
    for f in files:
        M.update(json.load(open(f)))
    table = {}
    for off in ('0', '5', '10', '20', '40'):
        for b in GROUPS:
            vals = dict(copy_rate=[], J1=[], dg_rel=[], dg_rel_per_copy=[], dgD2qk_rel=[], cos_CD=[])
            for s, rec in M.items():
                if off not in rec['at']:
                    continue
                x = rec['at'][off]
                tm, tr, base = x['terms']['groups'][b], x['transfer'][b], x['transfer']['base']
                vals['copy_rate'].append(tm['copy_rate'])
                vals['J1'].append(tm['J1'])
                vals['cos_CD'].append(tm['cos_CD'])
                vals['dg_rel'].append(tr['g'] / base['g'])
                vals['dg_rel_per_copy'].append(tr['g'] / base['g'] / tm['copy_rate'])
                vals['dgD2qk_rel'].append(tr['gD2_qk'] / base['gD2_qk'])
            table[f'{off}/{b}'] = {k: dict(median=float(np.median(v)), lo=float(np.min(v)), hi=float(np.max(v)), n=len(v))
                                   for k, v in vals.items() if v}
    json.dump(dict(per_seed=M, table=table), open(out, 'w'), indent=1)
    for k, v in table.items():
        print(k, '  '.join(f"{q}={x['median']:.3g} [{x['lo']:.3g},{x['hi']:.3g}]" for q, x in v.items()))
    return table


def write_spec(seeds, path, group, window_length, horizon, interv, scores, root=None):
    """Branch points by the online rule from the trunks' logs -> the arms' spec (checkpoint paths relative to the repo
    root). A trunk without a qualifying log is listed under 'untriggered'."""
    root = Path(root or RUNS / 'trunks')
    br, un = [], []
    for s in seeds:
        rows = [json.loads(l) for l in open(root / f's{s}' / 'log.jsonl')]
        bp = branch_point(rows)
        if bp is None:
            un.append(s)
            continue
        br.append(dict(seed=s, step=bp['step'], t0=bp['t'], C0=bp['int_C'], D0_score=bp['sel_D'],
                       start=str((root / f's{s}' / f"ckpt_{bp['step']}.pt").relative_to(ROOT))))
    spec = dict(branches=br, untriggered=un, group=group, params=list(GROUPS[group]), window_length=window_length,
                horizon=horizon, interv=interv, scores=scores, C_branch=C_BRANCH, D_star=D_STAR)
    json.dump(spec, open(path, 'w'), indent=1)
    return spec


def export(src, dest):
    import shutil
    src, dest = Path(src), Path(dest)
    for f in list(src.glob('*/log.jsonl')) + list(src.glob('*/mod.jsonl')) + list(src.glob('*/meta.json')) + \
            list(src.glob('*/done')) + list(src.glob('*/failed')) + list(src.glob('*/diverged')):
        d = dest / f.relative_to(src)
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, d)


# ------------------------------------------------------------------ checks
def checks():
    """(1) the decomposition on the balanced bank at initialization, mid-copy and at a late weight scale;
    (2) the implemented sub and sham updates against a direct calculation over one step from the same weights and batch:
    theta_sub' - theta_ord' = -lr u_{C,b} in b and 0 elsewhere, with u_{C,b} computed independently as the autograd
    gradient of -(C - 1/2)^2; theta_sham' - theta_ord' has norm lr |u_{C,b}| and zero overlap with grad_b C, grad_b D;
    (3) grad C against a central finite difference along a random direction;
    (4) the ordinary arm replays the trunk exactly (same minibatches)."""
    torch.set_num_threads(1)
    res = {}
    bi = bank('interv_dev')
    m = build(0)
    res['decomp_init'] = decomposition(m, bi)
    tr = trunk(0, t_max=3.0, log_every=10, out=RUNS / 'checks' / 'trunk_s0')
    ck = torch.load(tr / 'ckpt_20.pt')
    m.load_state_dict(ck['model'])
    res['decomp_t2'] = decomposition(m, bi)
    m2 = build(0)
    with torch.no_grad():
        for p in m2.parameters():
            p.mul_(1.5)
    res['decomp_scaled'] = decomposition(m2, bi)
    # one step, three arms, same batch
    names = [n for n, _ in m.named_parameters()]
    gen = torch.Generator().manual_seed(0)
    gen.set_state(ck['gen'])
    batch = tf.sample(BATCH, gen, exch=True)
    group = 'final_vo'
    after = {}
    for mode in ('ordinary', 'sub', 'sham'):
        mm = build(0)
        mm.load_state_dict(ck['model'])
        opt = torch.optim.SGD(mm.parameters(), lr=LR)
        opt.zero_grad()
        tf.loss_fn(mm, batch).backward()
        if mode != 'ordinary':
            mod, diag = modification(mm, mode, group, bi, sham_direction(mm, group, 0))
            with torch.no_grad():
                for p, v in zip(mm.parameters(), mod):
                    if v is not None:
                        p.grad += v
            res[f'diag_{mode}'] = diag
        opt.step()
        after[mode] = [p.detach().clone() for p in mm.parameters()]
    # direct calculation of u_{C,b}
    mm = build(0)
    mm.load_state_dict(ck['model'])
    X = bi['vm'] + bi['vo']
    C = (X * mm(bi['toks'])).mean() / 2
    u = torch.autograd.grad(-(C - 0.5) ** 2, list(mm.parameters()))  # = 2 e_C grad C
    err_in, err_out, unorm = 0.0, 0.0, 0.0
    for n, a, b_, uu in zip(names, after['sub'], after['ordinary'], u):
        if in_group(n, group):
            err_in = max(err_in, (a - b_ + LR * uu).abs().max().item())
            unorm += (uu ** 2).sum().item()
        else:
            err_out = max(err_out, (a - b_).abs().max().item())
    cd = cd_grads(mm, bi)
    dsh = [a - b_ for n, a, b_ in zip(names, after['sham'], after['ordinary']) if in_group(n, group)]
    gCb = [g for n, g in zip(names, cd['gC']) if in_group(n, group)]
    gDb = [g for n, g in zip(names, cd['gD']) if in_group(n, group)]
    nsh = math.sqrt(sum((x ** 2).sum().item() for x in dsh))
    res['update_check'] = dict(
        group=group, sub_minus_ord_plus_lr_u_max=err_in, scale_lr_u=LR * math.sqrt(unorm), outside_group_max=err_out,
        sham_outside_group_max=max((a - b_).abs().max().item() for n, a, b_ in zip(names, after['sham'], after['ordinary'])
                                   if not in_group(n, group)),
        sham_norm=nsh, lr_u_norm=LR * math.sqrt(unorm),
        sham_cos_gC=sum((x * g).sum().item() for x, g in zip(dsh, gCb)) / nsh / math.sqrt(sum((g ** 2).sum().item() for g in gCb)),
        sham_cos_gD=sum((x * g).sum().item() for x, g in zip(dsh, gDb)) / nsh / math.sqrt(sum((g ** 2).sum().item() for g in gDb)))
    # finite-difference grad C
    params = list(mm.parameters())
    gR = torch.Generator().manual_seed(11)
    dirs = [torch.randn(p.shape, generator=gR, dtype=p.dtype) for p in params]
    eps = 1e-5
    with torch.no_grad():
        Cs = []
        for sg in (1, -1):
            for p, d in zip(params, dirs):
                p += sg * eps * d
            Cs.append(((X * mm(bi['toks'])).mean() / 2).item())
            for p, d in zip(params, dirs):
                p -= sg * eps * d
    fd = (Cs[0] - Cs[1]) / (2 * eps)
    an = sum((g * d).sum().item() for g, d in zip(cd['gC'], dirs))
    res['gradC_fd'] = dict(fd=fd, autograd=an, rel_err=abs(fd - an) / abs(an))
    # replay: an ordinary arm from ckpt_0 matches the trunk's logged C, D at step 20 and 30
    a = arm(0, tr / 'ckpt_0.pt', 'ordinary', group, (0.0, 0.0), 3.0, RUNS / 'checks' / 'replay', 'interv_dev',
            ['selection'], gain_every=1e9)
    T = {r['step']: r for r in map(json.loads, open(tr / 'log.jsonl'))}
    A = {r['step']: r for r in map(json.loads, open(a / 'log.jsonl'))}
    res['replay_max_abs_D'] = max(abs(A[s]['selection_D'] - T[s]['sel_D']) for s in T if s in A)
    ok = (res['decomp_init']['grad_abs_err'] < 1e-12 and res['decomp_t2']['grad_abs_err'] < 1e-12
          and res['decomp_scaled']['grad_abs_err'] < 1e-12 and res['decomp_t2']['L_abs_err'] < 1e-14
          and res['update_check']['sub_minus_ord_plus_lr_u_max'] < 1e-14 and res['update_check']['outside_group_max'] == 0
          and res['update_check']['sham_outside_group_max'] == 0
          and abs(res['update_check']['sham_norm'] / res['update_check']['lr_u_norm'] - 1) < 1e-10
          and abs(res['update_check']['sham_cos_gC']) < 1e-10 and abs(res['update_check']['sham_cos_gD']) < 1e-10
          and res['gradC_fd']['rel_err'] < 1e-6 and res['replay_max_abs_D'] == 0)
    res['all_pass'] = bool(ok)
    CT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(CT / 'checks.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))
    assert ok, 'a check failed'


def seeds_arg(s):
    if '-' in s:
        a, b = s.split('-')
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(',')]


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--t_max', type=float, default=60.0)
    ap.add_argument('--spec', default=None)
    ap.add_argument('--jobs', type=int, default=30)
    ap.add_argument('--root', default=None)
    ap.add_argument('--interv', default='interv_dev')
    ap.add_argument('--score', default='selection')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.cmd == 'checks':
        checks()
    elif a.cmd == 'trunk':
        for s in seeds_arg(a.seeds):
            if s in FRESH_SEEDS:
                assert a.interv == 'interv_fresh' and a.score == 'eval_fresh'
                trunk(s, t_max=a.t_max, interv=a.interv, score=a.score, stop_at_branch=True,
                      out=RUNS / 'fresh_trunks' / f's{s}')
            else:
                trunk(s, t_max=a.t_max, interv=a.interv, score=a.score)
    elif a.cmd == 'measure':
        CT.mkdir(parents=True, exist_ok=True)
        res = measure(seeds_arg(a.seeds), interv=a.interv)
        json.dump(res, open(CT / f'measure_{a.seeds}.json', 'w'), indent=1)
    elif a.cmd == 'measure_fresh':
        res = measure([s for s in seeds_arg(a.seeds) if (RUNS / 'fresh_trunks' / f's{s}' / 'trigger').exists()],
                      root=RUNS / 'fresh_trunks', offsets=(0.0,), interv='interv_fresh')
        out = CT / 'fresh' / f'measure_fresh_{a.seeds}.json'
        json.dump(res, open(out, 'w'), indent=1)
    elif a.cmd == 'summarize_measure':
        summarize_measure(sorted(CT.glob('measure_*-*.json')), CT / 'measure_dev.json')
    elif a.cmd == 'spec':
        write_spec(seeds_arg(a.seeds), a.out, 'final_vo', 20.0, 4000.0, a.interv, [a.score])
    elif a.cmd == 'arms':
        run_arms(a.spec, a.jobs, a.root)
    elif a.cmd == 'export':
        export(a.root, a.out)
