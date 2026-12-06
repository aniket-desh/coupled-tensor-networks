"""Regenerate the lang-induction retrieval tree run with dense checkpoints, and branch from a checkpoint (Exp. 6).

The original run (studies/lang/lang-induction, retrieval_tree32_s0) kept no weights, so its checkpoints are
REGENERATED here. Configuration as there: untied 16-leaf TreeTN, r = 32, identity init (eps 0.1), init seed = data
seed index s, Adam, batch 256, peak LR 3e-4 (the original pilot's choice, read from results/analysis.json), 100-update
warmup then cosine to 0.1 x peak over a 60,000-update schedule (studies.rhm.train.lr_at), float32, online data from
a generator seeded with ONLINE_SEED + 1000 s. We stop early (default 6,000 updates) but keep the 60,000-update
schedule, so the LR at every step equals the original's. The data generator is torch.Generator(device) seeded as in
studies/lang/train.py run(). The original stream came from a CUDA generator; on --device cpu (the default, used for
seed 0) minibatches differ, so the curve can only match within seed-to-seed spread. --device cuda constructs the
stream exactly as the original code did (whether it matches bitwise also depends on the torch build and GPU).

A checkpoint at step s is the state after s updates: model, Adam state, the data generator's state (of the device's
generator), the device and the step, so a branch resumes exactly on that device (same minibatches, same Adam moments,
same LR schedule position).

    python -m studies.induction_dynamics.seq.train --seed 0 --steps 6000            # regenerate
    python -m studies.induction_dynamics.seq.train --pilot 300 --device cuda        # time updates, write nothing
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from studies.induction_dynamics.seq import probes as Pr
from studies.lang import common as L
from studies.lang import train as LT
from studies.rhm import train as T

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
FOLLOWUP = HERE.parent / 'followup'
ORIG = ROOT / 'studies/lang/lang-induction/results'
OUT = ROOT / 'runs/induction_dynamics/seq'
R, SCHED_T = 32, 60_000
CKPTS = sorted(set(range(0, 3001, 100)) | {3500, 4000, 5000, 6000})
LOG_EVERY = 50


def cfg(seed, r=R):
    """The lang-induction retrieval tree cfg (run.py: cfg(proc, 'tree', r, seed))."""
    return dict(process=dict(kind='retrieval', V=8, pseed=seed), model='tree', r=r, tie='none', perm=None, seed=seed,
                init='identity', init_eps=0.1, arm=f'tree{r}', r_ref=r, task='lang')


def original_lr(seed, r=R):
    """The original pilot's peak LR for this seed; seeds without an original run (3-7, follow-up) use 3e-4, the value
    every original seed 0-2 used (followup/PLAN.md section 1)."""
    runs = json.load(open(ORIG / 'analysis.json'))['runs']
    key = f'retrieval_tree{r}_s{seed}'
    if key in runs:
        return runs[key]['lr']
    assert {runs[f'retrieval_tree{r}_s{s}']['lr'] for s in range(3)} == {3e-4}
    return 3e-4


def data_seed(seed):
    return T.ONLINE_SEED + 1000 * seed + 0  # ci = 0 for retrieval in run.py


def save(path, model, opt, gen, c, step, lr):
    torch.save(dict(cfg=c, step=step, lr=lr, sched_T=SCHED_T, device=str(gen.device),
                    state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    opt=opt.state_dict(), gen=gen.get_state()), path)


def load(path, device=None):
    """(model, opt, gen, ckpt dict) restored from a checkpoint, on `device` (default: the device it was saved on).
    The generator is restored on the checkpoint's device type (CPU and CUDA generator states are not interchangeable),
    so continuing the saved stream needs the same device; branch() with stream > 0 can use any device."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    device = device or ck.get('device', 'cpu')
    model = L.build(ck['cfg']).to(device)
    model.load_state_dict(ck['state'])
    opt = T.make_opt(model.parameters(), ck['lr'])
    opt.load_state_dict(ck['opt'])
    gen = torch.Generator(ck.get('device', 'cpu')).manual_seed(0)
    gen.set_state(ck['gen'])
    return model, opt, gen, ck


def advance(model, opt, gen, proc, step, stop, peak_lr, on_step=None, lr_fn=None, post_step=None):
    """Updates step .. stop-1 (the LR schedule as in studies.rhm.train.train, or lr_fn(s) if given, e.g. a constant
    for plain SGD). on_step(s) runs before update s (and once at s = stop), for logging and checkpoints;
    post_step(model, s) runs after update s (the follow-up's sustained-copy condition)."""
    for s in range(step, stop):
        if on_step:
            on_step(s)
        for gr in opt.param_groups:
            gr['lr'] = lr_fn(s) if lr_fn else T.lr_at(s, peak_lr, SCHED_T)
        x, y = proc.sample_xy(T.BATCH, gen)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if post_step:
            post_step(model, s)
    if on_step:
        on_step(stop)


class Logger:
    """Held-out probe C, D every `every` steps and inside the `dense` windows, C, D on the extra `banks` (probes.BANKS
    names) every `bank_every` steps (default `every`), and the diagnostic loss/acc/KL (the original's 20,000-example
    set) every `diag_every` steps.

    dense: windows (lo, hi) or (lo, hi, stride), inclusive; held-out C, D at lo, lo + stride, ... <= hi (stride 1 if
    omitted). refine = (threshold, k) (follow-up): the model states of the last k steps are kept, and the first time a
    logged held-out D reaches `threshold`, the held-out C, D of the buffered steps between the previous logged step
    and this one are evaluated and inserted, so the first crossing is known at per-update resolution. The values are
    the same as logging every update (evaluation is deterministic), at a fraction of the cost."""

    def __init__(self, c, every=LOG_EVERY, diag_every=LOG_EVERY, device='cpu', dense=(), banks=(), bank_every=None,
                 refine=None):
        sets = LT.eval_sets(c['process'], argparse.Namespace(n_diag=L.N_DIAG, n_test=L.N_TEST))
        self.sets = {k: tuple(t.to(device) if t is not None else None for t in v) for k, v in sets.items()}
        self.fam, x = Pr.bank('held')
        self.x = x.to(device)
        self.every, self.diag_every = every, diag_every
        self.dense = [tuple(w) if len(w) == 3 else (w[0], w[1], 1) for w in dense]
        self.bank_every = bank_every or every
        self.log = dict(step=[], C=[], D=[], diag_step=[], diag_loss=[], diag_acc=[], diag_kl=[], refined_steps=[])
        self.banks = {}
        for b in banks:
            fam, xb = Pr.bank(b)
            self.banks[b] = (fam, xb.to(device))
            self.log.update({f'{b}_step': [], f'{b}_C': [], f'{b}_D': []})
        self.refine = tuple(refine) if refine else None
        self.buf, self.refined, self.scratch = [], False, None

    def logs_at(self, s):
        return s % self.every == 0 or any(lo <= s <= hi and (s - lo) % k == 0 for lo, hi, k in self.dense)

    def steps(self, start, stop):
        """The steps at which C, D on the held-out bank are logged over a run from start to stop (inclusive), before
        any refinement (which adds at most refine[1] - 1 steps)."""
        return [s for s in range(start, stop + 1) if self.logs_at(s)]

    def _cd(self, model, fam, x):
        with torch.no_grad():
            cd = Pr.CD(model, fam, x)
        return cd['C'].item(), cd['D'].item()

    def __call__(self, model, s):
        logged = self.logs_at(s)
        if self.refine and not self.refined:
            if logged:
                C, D = self._cd(model, self.fam, self.x)
                if D >= self.refine[0] and not self.log['step']:
                    self.refined = True  # already above the threshold at the first log: nothing to refine
                elif D >= self.refine[0]:
                    prev = self.log['step'][-1]
                    if self.scratch is None:
                        import copy
                        self.scratch = copy.deepcopy(model)
                    for t, st in self.buf:
                        if prev < t < s:
                            self.scratch.load_state_dict(st)
                            c, d = self._cd(self.scratch, self.fam, self.x)
                            self.log['step'].append(t), self.log['C'].append(c), self.log['D'].append(d)
                            self.log['refined_steps'].append(t)
                    self.refined = True
                    self.buf = []
                self.log['step'].append(s), self.log['C'].append(C), self.log['D'].append(D)
                if not self.refined:
                    self.buf = []
            else:
                self.buf.append((s, {k: v.detach().clone() for k, v in model.state_dict().items()}))
                self.buf = self.buf[-(self.refine[1] - 1):]
        elif logged:
            C, D = self._cd(model, self.fam, self.x)
            self.log['step'].append(s), self.log['C'].append(C), self.log['D'].append(D)
        if s % self.bank_every == 0:
            for b, (fam, xb) in self.banks.items():
                c, d = self._cd(model, fam, xb)
                self.log[f'{b}_step'].append(s), self.log[f'{b}_C'].append(c), self.log[f'{b}_D'].append(d)
        if s % self.diag_every == 0:
            xd, yd, pd, _ = self.sets['diag']
            ev = T.evaluate(model, xd, yd, pd, 'lang')
            self.log['diag_step'].append(s)
            for k in ('loss', 'acc', 'kl'):
                self.log[f'diag_{k}'].append(ev[k])


def branch(ckpt_path, stop, stream=0, pulse=None, every=LOG_EVERY, diag_every=200, device=None):
    """Resume a checkpoint to update `stop`, optionally after a pulse. stream 0 continues the saved minibatch stream
    (on the checkpoint's device); stream j > 0 a fresh stream on `device` seeded from (data seed, j), identical
    across arms. pulse(model) edits the parameters in place; the Adam moments and step count are carried over
    unchanged. Returns (pre-pulse C, D, log)."""
    model, opt, gen, ck = load(ckpt_path, device)
    device = str(next(model.parameters()).device)
    if stream:
        gen = torch.Generator(device).manual_seed(data_seed(ck['cfg']['seed']) + 100 * stream)
    assert torch.device(gen.device).type == torch.device(device).type, 'stream 0 continues on the checkpoint device'
    lg = Logger(ck['cfg'], every, diag_every, device)
    with torch.no_grad():
        pre = {k: v.item() for k, v in Pr.CD(model, lg.fam, lg.x).items() if k in ('C', 'D')}
    if pulse:
        pulse(model)
    advance(model, opt, gen, L.process(ck['cfg']).to(device), ck['step'], stop, ck['lr'], lambda s: lg(model, s))
    return pre, lg.log


def bayes_diag(seed, r=R):
    """Bayes accuracy and loss on seed `seed`'s diagnostic set. The diagnostic set is drawn from the process spec,
    which includes pseed = seed, so every seed has its own set and its own Bayes reference. Seeds 0-2 use the value
    the original run saved (curves.json); later seeds have no original run, so it is computed from the same set."""
    key = f'retrieval_tree{r}_s{seed}'
    cur = json.load(open(ORIG / 'curves.json'))
    if key in cur:
        return dict(cur[key]['bayes_diag'], source='original curves.json')
    sets = LT.eval_sets(cfg(seed, r)['process'], argparse.Namespace(n_diag=L.N_DIAG, n_test=L.N_TEST))
    return dict(T.bayes_ref('lang', sets['diag'][1], sets['diag'][2]), source='computed from the diagnostic set')


def compare(log, seed, r=R):
    """The regenerated curve against the original seeds' curves.json at the logged steps: first step with diagnostic
    accuracy >= 0.9 x Bayes (the regenerated seed's own Bayes accuracy, bayes_diag(seed)), and the diagnostic loss at
    fixed steps against the min-max envelope of the original seeds 0-2.

    Correction (follow-up audit, 2026-12-06): the first version used seed 0's Bayes accuracy for every regenerated
    seed. That moved seed 1's t90 from 2,100 to 2,050; the gate passed either way."""
    cur = json.load(open(ORIG / 'curves.json'))
    orig = [cur[f'retrieval_tree{r}_s{s}'] for s in range(3)]

    def t90(steps, acc, bayes_acc):
        return next((s for s, a in zip(steps, acc) if a >= 0.9 * bayes_acc), None)

    def at(c, s):
        i = min(range(len(c['step'])), key=lambda j: abs(c['step'][j] - s))
        return c['diag_loss'][i]

    bayes = bayes_diag(seed, r)
    reg = dict(step=log['diag_step'], diag_loss=log['diag_loss'])
    out = dict(seed=seed, bayes_ref=bayes, t90_regen=t90(log['diag_step'], log['diag_acc'], bayes['acc']),
               t90_orig=[t90(c['step'], c['diag_acc'], c['bayes_diag']['acc']) for c in orig], loss={})
    for s in (500, 1000, 1500, 2000, 2500, 3000, 4000, 6000):
        if s <= reg['step'][-1]:
            env = [at(c, s) for c in orig]
            out['loss'][s] = dict(regen=at(reg, s), orig_min=min(env), orig_max=max(env))
    return out


def gate(cmp, tol=0.05, rel=0.15):
    """The reproduction gate of PLAN.md section 1: t90 within [0.85 min, 1.15 max] of the original seeds' t90, and
    the diagnostic loss at the fixed steps inside the original seeds' envelope widened by `tol` nats."""
    lo, hi = (1 - rel) * min(cmp['t90_orig']), (1 + rel) * max(cmp['t90_orig'])
    t_ok = cmp['t90_regen'] is not None and lo <= cmp['t90_regen'] <= hi
    bad = [s for s, v in cmp['loss'].items() if not v['orig_min'] - tol <= v['regen'] <= v['orig_max'] + tol]
    return dict(passed=bool(t_ok and not bad and len(cmp['loss']) == 8), t90_window=[lo, hi], t90_ok=t_ok,
                loss_outside=bad, n_loss_steps=len(cmp['loss']))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=6000)
    p.add_argument('--pilot', type=int, default=0, help='time this many updates (plus one log) and exit')
    p.add_argument('--out', default=str(OUT))
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--results', default=str(FOLLOWUP / 'results' / 'regen'),
                   help='where the study record regen_s<seed>.json goes (the first round wrote seq/results/)')
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    dev = a.device
    c, lr = cfg(a.seed), original_lr(a.seed)
    torch.manual_seed(0)  # as studies/lang/train.py run()
    model, proc = L.build(c).to(dev), L.process(c).to(dev)
    opt = T.make_opt(model.parameters(), lr)
    gen = torch.Generator(dev).manual_seed(data_seed(a.seed))
    sync = torch.cuda.synchronize if dev == 'cuda' else (lambda: None)
    if a.pilot:
        lg = Logger(c, device=dev)
        t = time.time()
        lg(model, 0)
        sync()
        t_log = time.time() - t
        t = time.time()
        advance(model, opt, gen, proc, 0, a.pilot, lr)
        sync()
        ms = (time.time() - t) / a.pilot * 1e3
        print(json.dumps(dict(r=R, lr=lr, device=dev, ms_per_update=ms, s_per_log=t_log, updates=a.pilot,
                              threads=torch.get_num_threads(), device_name=T.device_note(dev))))
        return
    run = Path(a.out) / f'retrieval_tree{R}_s{a.seed}'
    run.mkdir(parents=True, exist_ok=True)
    lg = Logger(c, device=dev)
    t0 = time.time()

    def on_step(s):
        lg(model, s)
        if s in CKPTS:
            save(run / f'ckpt_{s}.pt', model, opt, gen, c, s, lr)
        if s % 500 == 0:
            print(f"step {s}: diag loss {lg.log['diag_loss'][-1]:.3f} acc {lg.log['diag_acc'][-1]:.3f} "
                  f"C {lg.log['C'][-1]:.3f} D {lg.log['D'][-1]:.3f} ({time.time() - t0:.0f} s)", flush=True)

    advance(model, opt, gen, proc, 0, a.steps, lr, on_step)
    res = dict(origin='regenerated', cfg=c, lr=lr, sched_T=SCHED_T, steps=a.steps, data_seed=data_seed(a.seed),
               device=dev, device_name=T.device_note(dev), dtype='float32', threads=torch.get_num_threads(),
               torch=torch.__version__, seconds=time.time() - t0, ckpts=[s for s in CKPTS if s <= a.steps],
               log=lg.log, compare=compare(lg.log, a.seed))
    res['gate'] = gate(res['compare'])
    T.dump(run / 'result.json', res)
    if a.out == str(OUT):  # only the real regeneration writes a study record, and never over an existing one
        dest = Path(a.results) / f'regen_s{a.seed}.json'
        assert not dest.exists(), f'{dest} exists; published records are not overwritten'
        dest.parent.mkdir(parents=True, exist_ok=True)
        T.dump(dest, res)
    print(json.dumps(dict(compare=res['compare'], gate=res['gate']), indent=1))


if __name__ == '__main__':
    main()
