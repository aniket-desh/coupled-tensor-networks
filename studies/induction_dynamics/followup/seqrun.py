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
INPUTS = HERE / 'worker' / 'results'  # seeds 3-7's committed regen, nomination and step-3 records (first worker)
OLD, NEW = (0, 1, 2), (3, 4, 5, 6, 7)
D_STAR = 1.2575999

# ---------------------------------------------------------------------------------------------- protocols
COMMON_2A = dict(horizon=4000, every=50, diag_every=200, optimizer=dict(name='adam'), banks=[], bank_every=None,
                 dense_rule='every update in [step0, step0 + 50]; every 10 updates in [t50 - 200, t50 + 200], where t50 '
                            'is the first 50-update grid step with held-out D >= D* in the seed\'s ordinary regen log; '
                            'the first logged D >= D* is refined to every update from the buffered states '
                            '(PLAN.md amendment 2)',
                 refine=[D_STAR, 10],
                 checkpoints='branch_points: historical rule for seeds 0-2, online plateau rule for seeds 3-7',
                 d_star='D_Bayes / 2 on the held-out bank (1.2576)', pulse='eps = 0.25 / ||grad_nominee C_disc||')
PROTOCOLS = {
    'rerun_2a': dict(COMMON_2A, arms=['ordinary', 'nominated', 'control', 'secondary'], streams=[0, 1, 2]),
    # streams 3-5: stream j is seeded ONLINE_SEED + 1000 s + 100 j and retrieval batches ignore pseed, so j >= 10
    # would replay another seed's streams (amendment 1 in PLAN.md)
    'pilot_2a': dict(COMMON_2A, arms=['ordinary', 'sham'], streams=[3, 4, 5]),
    # Stage 3 SGD learning-rate pilot (PLAN.md section 3a): ordinary plain SGD from each old seed's plateau checkpoint
    # on pilot stream 21, one run per LR; selection rule fixed in PLAN.md before it runs.
    'sgd_pilot': dict(horizon_after=4000, every=50, diag_every=100, banks=[], bank_every=None,
                      lrs=[0.003, 0.01, 0.03, 0.1, 0.3], arms=['ordinary'], streams=[6],
                      checkpoints='historical plateau of seeds 0-2', optimizer='sgd, constant LR, from the same weights'),
}
# Stage 3 (PLAN.md section 3): plateau and early-rise checkpoints, Adam continuation and plain SGD, arms below.
MECH = dict(every=50, diag_every=200, banks=['fresh', 'pos1_held'], bank_every=100, streams=[1, 2],
            refine=[D_STAR, 50],
            arms=['ordinary', 'sham_qr', 'nominated', 'control', 'gain', 'all_blocks', 'dose4', 'sustained'],
            checkpoints='plateau (historical rule for seeds 0-2, online for 3-7) and early rise (first D >= 0.25 D*)',
            pulse='eps = 0.25 / ||grad_nominee C_disc||; dose4 and sustained are new conditions')
SGD_LR = 0.1  # from analyze.sgd_lr on the pilot, recorded in PLAN.md section 3 before stage 3 runs
if SGD_LR is not None:
    # One factor at a time from the baseline (Adam, registered pulse, held-out bank at m* = 3): SGD runs carry the arms
    # the optimizer comparison needs and the held-out bank only; position, dose and supervision vary under Adam.
    PROTOCOLS['mech_adam'] = dict(MECH, horizon=3000, optimizer=dict(name='adam'))
    PROTOCOLS['mech_sgd'] = dict(MECH, horizon_after=4000, optimizer=dict(name='sgd', lr=SGD_LR), banks=[],
                                 arms=['ordinary', 'sham_qr', 'nominated', 'control', 'gain', 'all_blocks'])


def regen_log(seed):
    p = (STUDY / 'seq' / 'results' if seed in OLD else INPUTS / 'regen') / f'regen_s{seed}.json'
    return json.load(open(p))['log']


def nom_file(seed):
    return (STUDY / 'seq' / 'results' if seed in OLD else INPUTS / 'nominations') / f'nomination_s{seed}.json'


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
    if protocol in ('sgd_pilot', 'mech_adam', 'mech_sgd'):
        from studies.induction_dynamics.seq import run as R
        br = nom.get('branch_rule') or R.branch_rule(regen_log(seed), nom['d_star'], 'historical')
        pts = [br['plateau']] if protocol == 'sgd_pilot' else [br['plateau'], br['early']]
        return [x for x in pts if x is not None]
    return list(nom['branch_points'])


def log_spec(protocol, seed, step0):
    P = PROTOCOLS[protocol]
    spec = dict(every=P['every'], diag_every=P['diag_every'], banks=P['banks'], bank_every=P['bank_every'],
                refine=P.get('refine'))
    if protocol in ('rerun_2a', 'pilot_2a'):
        t = t50(seed)  # None if the ordinary regen never crossed D*: then only the post-pulse window is dense
        spec['dense'] = [(step0, step0 + 50, 1)] + ([(max(step0, t - 200), t + 200, 10)] if t is not None else [])
    elif protocol in ('mech_adam', 'mech_sgd'):
        spec['dense'] = [(step0, step0 + 50, 10)]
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
            if protocol == 'sgd_pilot':
                for lr in P['lrs']:
                    out.append(dict(protocol=protocol, seed=seed, step0=s, arm=f'ordinary_lr{lr:g}', recipe=None,
                                    stream=P['streams'][0], eps_block=None, threads=threads,
                                    horizon=s + P['horizon_after'], optimizer=dict(name='sgd', lr=lr),
                                    log=log_spec(protocol, seed, s)))
                continue
            for j in P['streams']:
                for arm, recipe in rec.items():
                    out.append(dict(protocol=protocol, seed=seed, step0=s, arm=arm, recipe=recipe, stream=j,
                                    eps_block=nm['nominated'] or nm['control'], threads=threads,
                                    horizon=P.get('horizon') or s + P['horizon_after'], optimizer=P['optimizer'],
                                    log=log_spec(protocol, seed, s)))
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


def nominate_pos1(seed):
    """Stage 3, descriptive: block products on the position-1 selection bank (designated source m* = 1, its own seed)
    at the seed's stage-3 checkpoints, with the frozen all-block rule applied there and the rank of the m* = 3
    registered nominee among all 31 blocks by s_b."""
    from studies.induction_dynamics.seq import probes as Pr
    from studies.induction_dynamics.seq import protocol as Pt
    from studies.induction_dynamics.seq import pulse as Pu
    from studies.induction_dynamics.seq import run as R
    nom = nom_record(seed)
    fam, x = Pr.bank('pos1_select')
    out = dict(seed=seed, bank='pos1_select', per_ckpt={})
    for s in checkpoints('mech_adam', seed, nom):
        m64 = R.model64(seed, s)
        C, D, gC, gD, pid = Pu.grads(m64, fam, x)
        prod = Pu.products(m64, gC, gD, pid)
        reg = nom['per_ckpt'][str(s)]['nomination']['nominated']
        allb = Pu.nominate_all(prod)
        out['per_ckpt'][s] = dict(C=C, D=D, products=prod, all_blocks=allb, registered_m3=reg,
                                  registered_m3_rank_s=allb['rank_s'].index(reg) + 1 if reg else None)
    Pt.dump(RES / 'pos1' / f'nomination_pos1_s{seed}.json', out)


def _time_one(a):
    import tempfile
    import torch
    from studies.induction_dynamics.seq import protocol as Pt
    from studies.induction_dynamics.seq import run as R
    threads, i, root = a
    torch.set_num_threads(threads)
    proto = Pt.Protocol(root, f'timing_{threads}', dict(timing=threads))
    t0 = time.time()
    R.branch_run(proto, 0, 400, 'ordinary', None, 20 + i, 0.0, 700, dict(name='adam'),
                 dict(every=50, diag_every=200, dense=[(400, 500)]))
    return time.time() - t0


def timing(configs):
    """Wall time of a 300-update ordinary branch with 101 dense held-out logs (seed 0, checkpoint 400), run as P
    parallel copies with T threads each, for each P x T in configs. Prints seconds per run and runs per hour."""
    import tempfile
    for pt in configs:
        P, T = map(int, pt.split('x'))
        with tempfile.TemporaryDirectory() as d:
            t0 = time.time()
            with mp.get_context('spawn').Pool(P) as pool:
                per = pool.map(_time_one, [(T, i, d) for i in range(P)])
            wall = time.time() - t0
        print(f'{P} procs x {T} threads: {sum(per) / P:.1f} s per run (300 updates + 101 evals), wall {wall:.1f} s, '
              f'{3600 * P / wall:.0f} such runs per hour', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('nominate', 'pulse', 'run', 'list', 'timing', 'nominate_pos1'))
    ap.add_argument('--configs', nargs='+', default=['4x8', '8x4', '16x2'])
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
        R.nominate(a.seed, rule='online', regen_path=INPUTS / 'regen' / f'regen_s{a.seed}.json',
                   out_path=nom_file(a.seed))
    elif a.cmd == 'pulse':
        assert a.seed in NEW
        R.pulse(a.seed, nom_path=nom_file(a.seed), out_path=RES / 'step3' / f'pulse_s{a.seed}.json')
    elif a.cmd == 'nominate_pos1':
        nominate_pos1(a.seed)
    elif a.cmd == 'timing':
        timing(a.configs)
    elif a.cmd == 'list':
        ts, sk = tasks(a.protocol, a.seeds, a.threads)
        for t in ts:
            print(t['seed'], t['step0'], t['arm'], t['stream'], t['recipe'], t['log'].get('dense'))
        print(len(ts), 'runs;', 'skipped:', sk)
    else:
        run(a.protocol, a.seeds, a.procs, a.threads)


if __name__ == '__main__':
    main()
