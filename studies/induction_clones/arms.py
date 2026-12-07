"""Training: held-out trunks to their fork checkpoint, and the plain-SGD arms from a fork checkpoint.

    python -m studies.induction_clones.arms trunk --r 32 --seed 8 [--device cpu]        # trunk to the fork rule
    python -m studies.induction_clones.arms arm --ckpt PATH --arm g0.5 --lr 0.05 --horizon 4000 --stream 1 --out F

Trunks use the first round's configuration (seq/train.py cfg: untied 16-leaf TreeTN, identity init eps 0.1, Adam,
batch 256, 100-update warmup then cosine over 60,000 updates, float32, online data seeded ONLINE_SEED + 1000 s) with
the peak LR the width's original pilot chose (3e-4 at r = 32, 1e-4 at r = 64; lang-induction analysis.json).  At every
FORK_EVERY-th update the selection-bank D is read; the fork checkpoint is the first with 0.25 D* <= D < D*.  If a
checkpoint first shows D >= D* the trunk is untriggered (skipped the window); likewise if no checkpoint qualifies by
TRUNK_MAX.

Arms (every arm from the same float32 fork checkpoint, fresh torch.optim.SGD, no momentum or weight decay, constant LR,
identical minibatches from a CPU generator seeded stream_seed(seed, stream)):
  'g1' ordinary, 'g0.5' and 'g2' the clones (A -> gamma A, B -> B / gamma), 'rot' the orthogonal-rotation control.
Logged: scoring-bank C, D every `every` updates; held-out cross-entropy (the 20,000-example diagnostic set of the
process instance) every `ce_every`; the minibatch loss averaged over each `every` updates; and every `sub_every` updates the subspace
diagnostic (diagnostic only, never used by a forecast): with U the checkpoint's reduced basis and v = -M_gamma grad L_pred
the arm's current full-batch velocity in original coordinates, the fraction of |v|^2 inside span(U), the fraction of
dD/dt it carries (grad D_disc . U U^T v / grad D_disc . v), and the fraction of the displacement theta - theta_0 inside
span(U)."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from studies.induction_clones import clones as K
from studies.induction_dynamics.seq import train as Tr
from studies.lang import common as L
from studies.lang import train as LT
from studies.rhm import train as T

HERE = Path(__file__).resolve().parent
RUNS = Tr.ROOT / 'runs' / 'induction_clones'
FORK_EVERY, FORK_LO, TRUNK_MAX = 100, 0.25, 4000
STOP_FRAC = 1.25  # an arm stops early once `stop_after` consecutive logged D are >= STOP_FRAC D* (well past onset)
PEAK_LR = {32: 3e-4, 64: 1e-4}


def stream_seed(seed, stream):
    """Continuation minibatch streams: disjoint from the first round's ONLINE_SEED + 1000 s + 100 j."""
    return 9_100_000 + 1000 * seed + stream


def meta(device):
    return dict(device=device, device_name=T.device_note(device), threads=torch.get_num_threads(),
                torch=torch.__version__, dtype_training='float32')


# ---------------------------------------------------------------------------------------------- trunks
def trunk(r, seed, device='cpu', out_dir=None):
    c, lr = Tr.cfg(seed, r), PEAK_LR[r]
    run = Path(out_dir or RUNS / f'trunk{r}_s{seed}')
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    model, proc = L.build(c).to(device), L.process(c).to(device)
    opt = T.make_opt(model.parameters(), lr)
    gen = torch.Generator(device).manual_seed(Tr.data_seed(seed))
    sel = K.probe_bank(K.SELECT_SEED)
    sets = LT.eval_sets(c['process'], argparse.Namespace(n_diag=L.N_DIAG, n_test=L.N_TEST))
    xd, yd, pd, _ = (t.to(device) if t is not None else None for t in sets['diag'])
    log = dict(step=[], C=[], D=[], diag_loss=[], diag_acc=[])
    state = dict(fork=None, status='no checkpoint in the window by TRUNK_MAX')
    t0 = time.time()
    for s in range(TRUNK_MAX + 1):
        if s % FORK_EVERY == 0:
            with torch.no_grad():
                C, D = K.cd(model, sel)
            ev = T.evaluate(model, xd, yd, pd, 'lang')
            for k, v in (('step', s), ('C', C.item()), ('D', D.item()), ('diag_loss', ev['loss']),
                         ('diag_acc', ev['acc'])):
                log[k].append(v)
            print(f'r{r} s{seed} step {s}: D/D* {D.item() / K.D_STAR:.3f} loss {ev["loss"]:.3f} '
                  f'({time.time() - t0:.0f}s)', flush=True)
            if D.item() >= K.D_STAR:
                state = dict(fork=None, status=f'untriggered: D >= D* first seen at {s}')
                break
            if s > 0 and D.item() >= FORK_LO * K.D_STAR:
                Tr.save(run / f'ckpt_{s}.pt', model, opt, gen, c, s, lr)
                state = dict(fork=s, status='ok')
                break
        if s == TRUNK_MAX:
            break
        for g in opt.param_groups:
            g['lr'] = T.lr_at(s, lr, Tr.SCHED_T)
        x, y = proc.sample_xy(T.BATCH, gen)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    res = dict(cfg=c, r=r, seed=seed, peak_lr=lr, sched_T=Tr.SCHED_T, data_seed=Tr.data_seed(seed),
               fork_every=FORK_EVERY, fork_lo=FORK_LO, d_star=K.D_STAR, select_seed=K.SELECT_SEED, log=log,
               seconds=time.time() - t0, meta=meta(device), **state)
    T.dump(run / 'trunk.json', res)
    return res


# ---------------------------------------------------------------------------------------------- arms
def make_arm(model, arm):
    if arm == 'rot':
        return K.rotate(model, K.rotation(model.r, dtype=model.C.dtype))
    return K.clone(model, float(arm[1:]))


def to_original(model, arm):
    if arm == 'rot':
        return K.unrotate(model, K.rotation(model.r, dtype=model.C.dtype))
    return K.unclone(model, float(arm[1:]))


def run_arm(ckpt, arm, lr, horizon, stream, every=10, ce_every=50, sub_every=100, n_pred=None, device='cpu',
            stop_after=20, min_stop=0):
    model, _, _, ck = Tr.load(ckpt, 'cpu')
    model = model.to(device)
    c, seed, step0 = ck['cfg'], ck['cfg']['seed'], ck['step']
    proc = L.process(c)
    gen = torch.Generator().manual_seed(stream_seed(seed, stream))
    score = K.probe_bank(K.SCORE_SEED)
    sets = LT.eval_sets(c['process'], argparse.Namespace(n_diag=L.N_DIAG, n_test=L.N_TEST))
    xd, yd = sets['diag'][0].to(device), sets['diag'][1].to(device)
    sub = None
    if sub_every:
        from studies.induction_clones import reduced as R
        m64 = K.clone(model, 1.0).double()
        red = R.Reduced(m64, K.pred_bank(c, n_pred), K.probe_bank(K.DISC_SEED))
        U, th0 = red.U.float().to(device), red.th0.float().to(device)
        mult = torch.ones(1) if arm == 'rot' else K.m_gamma(model, float(arm[1:]), torch.float32)
        mult = mult.to(device)
        pred = tuple(t.to(device) for t in K.pred_bank(c, n_pred))
        disc = K.probe_bank(K.DISC_SEED)
        sub = dict(step=[], v_frac=[], dD_frac=[], disp_frac=[], k=red.k)
        del red, m64
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()
    net = make_arm(model, arm)
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.0, weight_decay=0.0)
    log = dict(step=[], C=[], D=[], ce_step=[], ce=[], train_loss=[])
    acc, t0 = 0.0, time.time()
    for k in range(horizon + 1):
        if k % every == 0:
            with torch.no_grad():
                C, D = K.cd(net, score)
            log['step'].append(k), log['C'].append(C.item()), log['D'].append(D.item())
        if k % ce_every == 0:
            with torch.no_grad():
                ce = K.ce(net, xd, yd).item()
            log['ce_step'].append(k), log['ce'].append(ce)
            if not math.isfinite(ce):
                break
        if sub and k % sub_every == 0:
            orig = to_original(net, arm)
            th = K.flat(orig)
            gL = K.flat_grad(orig, K.ce(orig, *pred))
            _, Dd = K.cd(orig, disc)
            gD = K.flat_grad(orig, Dd)
            v = -mult * gL
            pv = U @ (U.T @ v)
            disp = th - th0
            sub['step'].append(k)
            sub['v_frac'].append(((U.T @ v).norm() ** 2 / v.norm() ** 2).item())
            sub['dD_frac'].append(((gD @ pv) / (gD @ v)).item())
            sub['disp_frac'].append(((U.T @ disp).norm() ** 2 / max(disp.norm() ** 2, 1e-30)).item())
        if k == horizon:
            break
        if (stop_after and k >= min_stop and len(log['D']) >= stop_after
                and min(log['D'][-stop_after:]) >= STOP_FRAC * K.D_STAR):
            break
        x, y = proc.sample_xy(T.BATCH, gen)
        loss = F.cross_entropy(net(x.to(device)), y.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        acc = acc + loss.item()
        if (k + 1) % every == 0:  # minibatch loss, averaged over each logging interval
            log['train_loss'].append(acc / every)
            acc = 0.0
    return dict(ckpt=str(ckpt), seed=seed, r=c['r'], step0=step0, arm=arm, lr=lr, horizon=horizon, stream=stream,
                stream_seed=stream_seed(seed, stream), every=every, ce_every=ce_every, sub_every=sub_every,
                stop_after=stop_after, stop_frac=STOP_FRAC, min_stop=min_stop, stopped_at=k,
                n_pred=n_pred, score_seed=K.SCORE_SEED, d_star=K.D_STAR, log=log, subspace=sub,
                seconds=time.time() - t0, meta=meta(device),
                started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t0)),
                finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('trunk', 'arm'))
    p.add_argument('--r', type=int, default=32)
    p.add_argument('--seed', type=int)
    p.add_argument('--ckpt')
    p.add_argument('--arm')
    p.add_argument('--lr', type=float)
    p.add_argument('--horizon', type=int)
    p.add_argument('--stream', type=int)
    p.add_argument('--every', type=int, default=10)
    p.add_argument('--ce_every', type=int, default=50)
    p.add_argument('--min_stop', type=int, default=0, help='no early stop before this update')
    p.add_argument('--sub_every', type=int, default=100)
    p.add_argument('--n_pred', type=int, default=8192)
    p.add_argument('--out')
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--forecast_commit', default=None, help='held-out arms: the commit holding this seed\'s forecast')
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if a.what == 'trunk':
        trunk(a.r, a.seed, a.device, a.out)
        return
    out = Path(a.out)
    if out.exists():
        print('exists', out)
        return
    res = run_arm(a.ckpt, a.arm, a.lr, a.horizon, a.stream, a.every, a.ce_every, a.sub_every, a.n_pred, a.device,
                  min_stop=a.min_stop)
    res['forecast_commit'] = a.forecast_commit
    out.parent.mkdir(parents=True, exist_ok=True)
    T.dump(out, res)
    print('done', out, f"{res['seconds']:.0f}s")


if __name__ == '__main__':
    main()
