"""Follow-up drivers: new tree seeds, stage 2a (the per-update rerun of the sequence null) and stage 3 (the
mechanistic follow-up). Rules are in PLAN.md; every protocol's spec is written to its manifest on first use and
checked on every later use (seq/protocol.py).

    python -m studies.induction_dynamics.followup.seqrun nominate --seed 3          # new seed: online rule
    python -m studies.induction_dynamics.followup.seqrun pulse --seed 3             # step-3 held-out responses
    python -m studies.induction_dynamics.followup.seqrun run rerun_2a --seeds 0 1 2 --procs 8 --threads 4
    python -m studies.induction_dynamics.followup.seqrun list rerun_2a --seeds 0 1 2

Seeds 0-2 use the first round's published regen and nomination records (historical branch rule); seeds 3-7 use
their regenerated records in followup/worker/results/{regen,nominations}/ (online plateau rule). Runs go to
followup/worker/results/protocols/<protocol>/runs/, one JSON per run.
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
# Sequence-run outputs live in the worker experiment's folder, so they come back with it; FOLLOWUP_RESULTS overrides.
RES = Path(os.environ.get('FOLLOWUP_RESULTS', HERE / 'worker' / 'results'))
PROTO_ROOT = RES / 'protocols'
OLD, NEW = (0, 1, 2), (3, 4, 5, 6, 7)
D_STAR = 1.2575999

# ---------------------------------------------------------------------------------------------- protocols
COMMON_2A = dict(horizon=4000, every=50, diag_every=200, optimizer=dict(name='adam'), banks=[], bank_every=None,
                 dense_rule='every update in [step0, step0 + 50] and in [t50 - 200, t50 + 200], where t50 is the '
                            'first 50-update grid step with held-out D >= D* in the seed\'s ordinary regen log',
                 checkpoints='branch_points: historical rule for seeds 0-2, online plateau rule for seeds 3-7',
                 d_star='D_Bayes / 2 on the held-out bank (1.2576)', pulse='eps = 0.25 / ||grad_nominee C_disc||')
PROTOCOLS = {
    'rerun_2a': dict(COMMON_2A, arms=['ordinary', 'nominated', 'control', 'secondary'], streams=[0, 1, 2]),
    'pilot_2a': dict(COMMON_2A, arms=['ordinary', 'sham'], streams=[11, 12, 13]),
}


def regen_log(seed):
    p = (STUDY / 'seq' / 'results' if seed in OLD else RES / 'regen') / f'regen_s{seed}.json'
    return json.load(open(p))['log']


def nom_file(seed):
    return (STUDY / 'seq' / 'results' if seed in OLD else RES / 'nominations') / f'nomination_s{seed}.json'


def nom_record(seed):
    """The seed's nomination record; for seeds 0-2 (published before the all-block rule existed) the all-block
    nominee is added from the saved products, which is all that rule reads."""
    from studies.induction_dynamics.seq import pulse as Pu
    nom = json.load(open(nom_file(seed)))
    for s in nom['branch_points']:
        rec = nom['per_ckpt'][str(s)]
        rec.setdefault('nomination_all_blocks', Pu.nominate_all(rec['products']))
    return nom


def t50(seed):
    lg = regen_log(seed)
    return next((s for s, d in zip(lg['step'], lg['D']) if s % 50 == 0 and d >= D_STAR), None)


def checkpoints(protocol, seed, nom):
    """The branch checkpoints a protocol uses for a seed."""
    return list(nom['branch_points'])


def log_spec(protocol, seed, step0):
    P = PROTOCOLS[protocol]
    spec = dict(every=P['every'], diag_every=P['diag_every'], banks=P['banks'], bank_every=P['bank_every'])
    if protocol in ('rerun_2a', 'pilot_2a'):
        t = t50(seed)  # None if the ordinary regen never crossed D*: then only the post-pulse window is dense
        spec['dense'] = [(step0, step0 + 50)] + ([(max(step0, t - 200), t + 200)] if t is not None else [])
    return spec


def tasks(protocol, seeds, threads):
    """One task per (seed, checkpoint, arm, stream) the protocol defines, with the arms skipped at each checkpoint
    (and why) listed separately."""
    from studies.induction_dynamics.seq import run as R
    P = PROTOCOLS[protocol]
    out, skipped = [], []
    for seed in seeds:
        nom = nom_record(seed)
        for s in checkpoints(protocol, seed, nom):
            rec = R.arm_recipes(nom['per_ckpt'][str(s)], P['arms'])
            skipped += [dict(seed=seed, step0=s, arm=a, why=w) for a, w in rec.pop('_skipped').items()]
            nm = nom['per_ckpt'][str(s)]['nomination']
            for j in P['streams']:
                for arm, recipe in rec.items():
                    out.append(dict(protocol=protocol, seed=seed, step0=s, arm=arm, recipe=recipe, stream=j,
                                    eps_block=nm['nominated'] or nm['control'], threads=threads,
                                    horizon=P['horizon'], optimizer=P['optimizer'], log=log_spec(protocol, seed, s)))
    return out, skipped


def do_task(t):
    import torch
    from studies.induction_dynamics.seq import probes as Pr
    from studies.induction_dynamics.seq import protocol as Pt
    from studies.induction_dynamics.seq import pulse as Pu
    from studies.induction_dynamics.seq import run as R
    torch.set_num_threads(t['threads'])
    proto = Pt.Protocol(PROTO_ROOT, t['protocol'], PROTOCOLS[t['protocol']])
    fd_xd = Pr.bank('disc')
    eps = 0.0
    if t['recipe'] is not None:
        m64 = R.model64(t['seed'], t['step0'])
        _, _, gC, _, pid = Pu.grads(m64, *fd_xd)
        eps = R.pulse_norm(gC, pid, m64, R.BYNAME[t['eps_block']])
    t0 = time.time()
    st = R.branch_run(proto, t['seed'], t['step0'], t['arm'], t['recipe'], t['stream'], eps, t['horizon'],
                      t['optimizer'], t['log'], fd_xd=fd_xd)
    return f"s{t['seed']} {t['step0']} {t['arm']} stream{t['stream']}: {st} in {time.time() - t0:.0f} s"


def run(protocol, seeds, procs, threads):
    from studies.induction_dynamics.seq import protocol as Pt
    Pt.Protocol(PROTO_ROOT, protocol, PROTOCOLS[protocol])  # create or validate the manifest before forking
    ts, skipped = tasks(protocol, seeds, threads)
    Pt.dump(PROTO_ROOT / protocol / f'skipped_s{"_".join(map(str, seeds))}.json', skipped)
    prog = os.environ.get('ORCH_PROGRESS')
    print(f'{protocol}: {len(ts)} runs for seeds {seeds} on {procs} processes x {threads} threads; '
          f'{len(skipped)} arm-checkpoints skipped', flush=True)
    t0, done = time.time(), 0
    with mp.get_context('spawn').Pool(procs, maxtasksperchild=8) as pool:
        for msg in pool.imap_unordered(do_task, ts):
            done += 1
            print(f'[{done}/{len(ts)} {time.time() - t0:.0f} s] {msg}', flush=True)
            if prog:
                Path(prog).write_text(f'{protocol}: {done} of {len(ts)} runs\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('nominate', 'pulse', 'run', 'list'))
    ap.add_argument('protocol', nargs='?')
    ap.add_argument('--seed', type=int)
    ap.add_argument('--seeds', type=int, nargs='+', default=list(OLD))
    ap.add_argument('--procs', type=int, default=1)
    ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    from studies.induction_dynamics.seq import run as R
    if a.cmd == 'nominate':
        assert a.seed in NEW, 'seeds 0-2 keep their published nominations'
        R.nominate(a.seed, rule='online', regen_path=RES / 'regen' / f'regen_s{a.seed}.json',
                   out_path=nom_file(a.seed))
    elif a.cmd == 'pulse':
        assert a.seed in NEW
        R.pulse(a.seed, nom_path=nom_file(a.seed), out_path=RES / 'step3' / f'pulse_s{a.seed}.json')
    elif a.cmd == 'list':
        ts, sk = tasks(a.protocol, a.seeds, a.threads)
        for t in ts:
            print(t['seed'], t['step0'], t['arm'], t['stream'], t['recipe'], t['log'].get('dense'))
        print(len(ts), 'runs;', 'skipped:', sk)
    else:
        run(a.protocol, a.seeds, a.procs, a.threads)


if __name__ == '__main__':
    main()
