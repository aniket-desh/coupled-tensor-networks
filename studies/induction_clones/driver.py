"""Task lists for the workers, run as parallel subprocesses (each with its own thread count).

    python -m studies.induction_clones.driver dev_fork                       # coordinator: dev seeds' fork rule
    python -m studies.induction_clones.driver dev --out DIR --procs 12 --threads 2 --fprocs 8
    python -m studies.induction_clones.driver list dev --out DIR            # print the tasks

Every task writes one JSON and is skipped if it exists, so a phase can be rerun after an interruption."""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from studies.induction_clones import clones as K
from studies.induction_dynamics.seq import train as Tr
from studies.rhm import train as T

HERE = Path(__file__).resolve().parent
DEV_SEEDS = tuple(range(8))
DEV_LRS = (0.05, 0.1, 0.2)
DEV_SPREAD_LRS = (0.05, 0.1)
T_HORIZON_DEV = 250.0  # gradient-flow time; updates = T / eta


def dev_ckpt(seed, step):
    return Tr.ROOT / 'runs/induction_dynamics/seq' / f'retrieval_tree32_s{seed}' / f'ckpt_{step}.pt'


def dev_fork(out=HERE / 'results' / 'dev_fork.json'):
    """The fork rule on the development trunks' saved checkpoints (every 100 updates): selection-bank D/D* at each,
    and the first with 0.25 D* <= D < D*."""
    torch.set_num_threads(1)
    sel = K.probe_bank(K.SELECT_SEED)
    res = {}
    for s in DEV_SEEDS:
        rows, fork = [], None
        for step in range(100, 2100, 100):
            m = Tr.load(dev_ckpt(s, step), 'cpu')[0]
            with torch.no_grad():
                C, D = K.cd(m, sel)
            rows.append(dict(step=step, C=C.item(), D=D.item(), D_frac=D.item() / K.D_STAR))
            if D.item() >= K.D_STAR:
                break
            if D.item() >= 0.25 * K.D_STAR:
                fork = step
                break
        res[s] = dict(fork=fork, rows=rows)
        print(s, fork, flush=True)
    T.dump(out, dict(select_seed=K.SELECT_SEED, d_star=K.D_STAR, spacing=100, seeds=res))


def cadence(lr):
    """Logging in gradient-flow time: D every t = 1, held-out CE every t = 5, subspace diagnostic every t = 10."""
    return dict(every=max(1, round(1 / lr)), ce_every=max(1, round(5 / lr)), sub_every=max(1, round(10 / lr)))


def arm_cmd(ckpt, arm, lr, horizon, stream, out, threads, sub=True, n_pred=8192):
    c = cadence(lr)
    return [sys.executable, '-m', 'studies.induction_clones.arms', 'arm', '--ckpt', str(ckpt), '--arm', arm,
            '--lr', str(lr), '--horizon', str(horizon), '--stream', str(stream), '--every', str(c['every']),
            '--ce_every', str(c['ce_every']), '--sub_every', str(c['sub_every'] if sub else 0),
            '--n_pred', str(n_pred), '--out', str(out), '--threads', str(threads)]


def fc_cmd(ckpt, out, n_pred, rtol, t_end, threads, linear=True, device=None):
    cmd = [sys.executable, '-m', 'studies.induction_clones.forecast', '--ckpt', str(ckpt), '--out', str(out),
           '--n_pred', str(n_pred), '--rtol', str(rtol), '--t_end', str(t_end), '--threads', str(threads)]
    return cmd + ([] if linear else ['--no_linear']) + (['--device', device] if device else [])


def dev_tasks(out, threads, fthreads):
    forks = {int(s): v['fork'] for s, v in json.load(open(HERE / 'results' / 'dev_fork.json'))['seeds'].items()}
    fc, arms = [], []
    for s in DEV_SEEDS:
        ck = dev_ckpt(s, forks[s])
        fc.append(fc_cmd(ck, out / 'forecasts' / f's{s}_n8192_rtol1e-06.json', 8192, 1e-6, T_HORIZON_DEV, fthreads))
    for s in (0, 1):  # convergence: bank size and solver tolerance (nonlinear flow only)
        ck = dev_ckpt(s, forks[s])
        for n, rt in ((8192, 1e-5), (8192, 1e-7), (2048, 1e-6), (16384, 1e-6)):
            fc.append(fc_cmd(ck, out / 'forecasts' / f's{s}_n{n}_rtol{rt:.0e}.json', n, rt, T_HORIZON_DEV, fthreads,
                             linear=False))
    for lr in DEV_LRS:
        H = round(T_HORIZON_DEV / lr)
        for s in DEV_SEEDS:
            ck = dev_ckpt(s, forks[s])
            for arm in ('g1', 'g0.5', 'g2', 'rot'):
                arms.append(arm_cmd(ck, arm, lr, H, 1, out / 'arms' / f's{s}_lr{lr:g}_st1_{arm}.json', threads))
            if lr in DEV_SPREAD_LRS:
                for st in (2, 3, 4):
                    for arm in ('g1', 'g0.5', 'g2'):
                        arms.append(arm_cmd(ck, arm, lr, H, st, out / 'arms' / f's{s}_lr{lr:g}_st{st}_{arm}.json',
                                            threads, sub=False))
    return fc, arms


def heldout_tasks(phase, r, seeds, out, threads, P):
    """Held-out phases with the preregistered parameters P (PREREG.md): 'trunks' (to the fork rule), 'forecasts'
    (from each fork checkpoint), 'arms' (g0.5, g1, g2, rot on the preregistered stream)."""
    from studies.induction_clones import arms as Ar
    cmds = []
    for s in seeds:
        run = Ar.RUNS / f'trunk{r}_s{s}'
        if phase == 'trunks':
            cmds.append([sys.executable, '-m', 'studies.induction_clones.arms', 'trunk', '--r', str(r), '--seed', str(s),
                         '--device', P['trunk_device'], '--threads', str(threads), '--out', str(run)])
            continue
        tj = run / 'trunk.json'
        if not tj.exists() or json.load(open(tj))['fork'] is None:
            continue  # untriggered (or not trained): no forecast, no arms
        ck = run / f"ckpt_{json.load(open(tj))['fork']}.pt"
        if phase == 'forecasts':
            cmds.append(fc_cmd(ck, out / 'forecasts' / f'r{r}_s{s}.json', P['n_pred'], P['rtol'], P['eta'] * P['horizon'],
                               threads) + ['--device', P['fc_device']])
        elif phase == 'arms':
            if not (out / 'forecasts' / f'r{r}_s{s}.json').exists():
                continue  # not forecast: no arms (PREREG section 7, counting)
            for arm in ('g1', 'g0.5', 'g2', 'rot'):
                cmds.append(arm_cmd(ck, arm, P['eta'], P['horizon'], P['stream'], out / 'arms' / f'r{r}_s{s}_{arm}.json',
                                    threads, n_pred=P['n_pred']) + ['--device', P['arm_device'], '--min_stop', '1300']
                            + (['--forecast_commit', P['forecast_commit']] if P.get('forecast_commit') else []))
    return cmds


def out_of(cmd):
    o = Path(cmd[cmd.index('--out') + 1])
    return o / 'trunk.json' if cmd[3] == 'trunk' else o


def run_pool(cmds, procs, logdir):
    logdir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in cmds if not out_of(c).exists()]
    print(f'{len(todo)} of {len(cmds)} tasks to run with {procs} processes', flush=True)

    def one(c):
        o = out_of(c)
        t = time.time()
        with open(logdir / (o.stem + '.log'), 'w') as f:
            rc = subprocess.run(c, stdout=f, stderr=subprocess.STDOUT).returncode
        print(f'{"ok" if rc == 0 else "FAILED rc=%d" % rc} {o.name} {time.time() - t:.0f}s', flush=True)
        return rc
    with ThreadPoolExecutor(procs) as ex:
        rcs = list(ex.map(one, todo))
    return sum(r != 0 for r in rcs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('dev_fork', 'dev', 'dev_fc', 'dev_conv', 'list', 'heldout'))
    p.add_argument('phase', nargs='?')
    p.add_argument('--out', default=str(HERE / 'dev32' / 'results'))
    p.add_argument('--procs', type=int, default=12)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--fprocs', type=int, default=8)
    p.add_argument('--fthreads', type=int, default=1)
    p.add_argument('--r', type=int, default=32)
    p.add_argument('--seeds', type=int, nargs='+')
    p.add_argument('--device', default=None, help='forecast device for dev_fc / dev_conv')
    p.add_argument('--forecast_commit', default=None, help='heldout arms: the commit of this width\'s forecasts')
    a = p.parse_args()
    if a.what == 'dev_fork':
        return dev_fork()
    out = Path(a.out)
    if a.what == 'dev_conv':  # dev32 amendment 1: the convergence forecasts after the arms, t_end = 100
        forks = {int(k): v['fork'] for k, v in json.load(open(HERE / 'results' / 'dev_fork.json'))['seeds'].items()}
        cmds = []
        for s in (0, 1):
            for n, rt in ((8192, 1e-5), (8192, 1e-7), (2048, 1e-6), (16384, 1e-6)):
                o = out / 'forecasts' / f's{s}_n{n}_rtol{rt:.0e}.json'
                if o.exists() and 'placeholder' in json.load(open(o)):
                    o.unlink()
                cmds.append(fc_cmd(dev_ckpt(s, forks[s]), o, n, rt, 100.0, a.fthreads, linear=False, device=a.device))
        failed = run_pool(cmds, a.procs, out / 'logs')
        print('failed', failed)
        sys.exit(1 if failed else 0)
    if a.what == 'dev_fc':  # dev32 amendment 2: the primary development forecasts on the second worker
        fc = [c + (['--device', a.device] if a.device else []) for c in dev_tasks(out, a.threads, a.fthreads)[0][:8]]
        failed = run_pool(fc, a.procs, out / 'logs')
        print('failed', failed)
        sys.exit(1 if failed else 0)
    if a.what == 'heldout':
        if a.phase == 'arms' and not a.forecast_commit:
            sys.exit('heldout arms needs --forecast_commit (the commit holding this width\'s forecasts)')
        from studies.induction_clones import prereg
        cmds = heldout_tasks(a.phase, a.r, a.seeds, out, a.threads,
                             dict(prereg.params(a.r), forecast_commit=a.forecast_commit))
        failed = run_pool(cmds, a.procs, out / 'logs')
        if a.phase == 'trunks':  # copy the trunk records into the results folder
            from studies.induction_clones import arms as Ar
            for s in a.seeds:
                tj = Ar.RUNS / f'trunk{a.r}_s{s}' / 'trunk.json'
                if tj.exists():
                    (out / 'trunks').mkdir(parents=True, exist_ok=True)
                    (out / 'trunks' / f'r{a.r}_s{s}.json').write_text(tj.read_text())
        print('failed', failed)
        sys.exit(1 if failed else 0)
    fc, arms = dev_tasks(out, a.threads, a.fthreads)
    if a.what == 'list':
        for c in fc + arms:
            print(' '.join(c[1:]))
        print(len(fc), 'forecasts', len(arms), 'arms')
        return
    with ThreadPoolExecutor(2) as ex:
        f1 = ex.submit(run_pool, fc, a.fprocs, out / 'logs')
        f2 = ex.submit(run_pool, arms, a.procs, out / 'logs')
        failed = f1.result() + f2.result()
    print('failed', failed)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
