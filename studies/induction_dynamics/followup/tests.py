"""Regression tests for the follow-up audit fixes (BRIEF.md section 1). Each test targets the failure it names.

    python -m studies.induction_dynamics.followup.tests        (about 1-2 minutes on one core; exits 1 on failure)
"""
import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEQ = HERE.parent / 'seq'


def test_gate_uses_matching_seed_reference():
    """Item 1. A synthetic log whose accuracy passes 0.9 x Bayes(seed 0) one step before 0.9 x Bayes(seed 1): the
    seed-1 gate must report the later step. Then the saved logs give t90 = 2150 / 2100 / 2250."""
    from studies.induction_dynamics.seq import train as Tr
    b0, b1 = Tr.bayes_diag(0)['acc'], Tr.bayes_diag(1)['acc']
    assert 0.9 * b0 < 0.9 * b1
    steps = list(range(0, 3001, 50))
    acc = [0.5] * len(steps)
    i = steps.index(2050)
    acc[i] = (0.9 * b0 + 0.9 * b1) / 2  # passes seed 0's bar, not seed 1's
    acc[i + 1:] = [0.96] * (len(steps) - i - 1)
    log = dict(diag_step=steps, diag_acc=acc, diag_loss=[1.0] * len(steps))
    assert Tr.compare(log, 0)['t90_regen'] == 2050
    assert Tr.compare(log, 1)['t90_regen'] == 2100, Tr.compare(log, 1)['t90_regen']
    t90 = [Tr.compare(json.load(open(SEQ / 'results' / f'regen_s{s}.json'))['log'], s)['t90_regen'] for s in range(3)]
    assert t90 == [2150, 2100, 2250], t90


def test_bayes_reference_computed_matches_original():
    """New seeds compute their Bayes accuracy from their own diagnostic set; the same computation must reproduce
    the original run's saved value for seeds 0-2 (float32 to 1e-6)."""
    import argparse
    from studies.induction_dynamics.seq import train as Tr
    from studies.lang import common as L
    from studies.lang import train as LT
    from studies.rhm import train as T
    for s in range(3):
        sets = LT.eval_sets(Tr.cfg(s)['process'], argparse.Namespace(n_diag=L.N_DIAG, n_test=L.N_TEST))
        got = T.bayes_ref('lang', sets['diag'][1], sets['diag'][2])
        ref = Tr.bayes_diag(s)
        assert abs(got['acc'] - ref['acc']) < 1e-6 and abs(got['loss'] - ref['loss']) < 1e-5, (s, got, ref)


def test_branch_rule_outcomes():
    """Item 2. A no-rise log returns explicit 'not reached' outcomes instead of an empty-min error; a rise at the
    first eligible checkpoint gives 'plateau unavailable' instead of silently using 300; the historical rule
    reproduces the published branch points; the online rule decides from the current checkpoint only."""
    from studies.induction_dynamics.seq import run as R
    from studies.induction_dynamics.seq import train as Tr
    ds = 1.2576
    steps = list(range(0, 4001, 50))
    flat = dict(step=steps, C=[1.2] * len(steps), D=[0.001] * len(steps))
    for rule in ('historical', 'online'):
        r = R.branch_rule(flat, ds, rule)
        assert r['plateau'] is None and r['early'] is None and r['mid'] is None, r
        assert r['status']['plateau'].startswith('stage not reached') and r['status']['mid'].startswith('stage not')
        assert R.branch_points(flat, ds, rule) == []
    jump = dict(step=steps, C=[1.2] * len(steps), D=[0.001 if s < 300 else 0.7 for s in steps])
    r = R.branch_rule(jump, ds, 'historical')
    assert r['plateau'] is None and r['status']['plateau'].startswith('plateau unavailable'), r
    r = R.branch_rule(jump, ds, 'online')
    assert r['plateau'] is None and r['status']['plateau'].startswith('plateau unavailable'), r
    for s in range(3):
        rg = json.load(open(SEQ / 'results' / f'regen_s{s}.json'))
        nom = json.load(open(SEQ / 'results' / f'nomination_s{s}.json'))
        assert R.branch_points(rg['log'], nom['d_star']) == nom['branch_points'], s
    # online: truncating the log after a checkpoint does not change a plateau already chosen
    rg = json.load(open(SEQ / 'results' / 'regen_s0.json'))['log']
    full = R.branch_rule(rg, ds, 'online')['plateau']
    k = rg['step'].index(full) + 1
    cut = {key: rg[key][:k] for key in ('step', 'C', 'D')}
    assert R.branch_rule(cut, ds, 'online', horizon=full + 1)['plateau'] == full
    assert Tr.CKPTS  # used by branch_rule


def test_censoring_fallback():
    """Item 2. An ordinary arm that never crosses D* is censored (kept, not dropped) and gets the declared
    descriptive fallback threshold from another seed's regenerated run."""
    from studies.induction_dynamics.seq import summarize as S
    logs = {s: json.load(open(SEQ / 'results' / f'regen_s{s}.json'))['log'] for s in range(3)}
    fb = S.fallback_threshold(0, logs)
    assert fb['from_seed'] == 1 and abs(fb['threshold'] - dict(zip(logs[1]['step'], logs[1]['D']))[6000] / 2) < 1e-15
    steps = list(range(400, 4001, 50))
    D = list(np.linspace(0.0, 1.0, len(steps)))
    out = S.crossing_outcome(steps, D, 1.2576, fb)
    assert out['censored'] and out['t'] is None and out['horizon'] == 4000 and 'fallback' in out


def test_protocol_validation():
    """Item 2. A protocol directory refuses a changed spec; a cached run is refused if its terminal step, cadence,
    run spec or checkpoint identity differ; a valid one is accepted."""
    from studies.induction_dynamics.seq import protocol as Pt
    with tempfile.TemporaryDirectory() as d:
        spec = dict(horizon=4000, every=50)
        p = Pt.Protocol(d, 'demo', spec)
        try:
            Pt.Protocol(d, 'demo', dict(spec, horizon=3000))
            raise AssertionError('changed spec accepted')
        except ValueError:
            pass
        rs = dict(seed=0, step0=400, arm='nominated', stream=1, optimizer='adam')
        steps = list(range(400, 4001, 50))
        p.save(rs, dict(log=dict(step=steps), ckpt_sha256='abc'))
        assert p.cached(rs, 'abc', steps) is not None
        assert p.cached(dict(rs, stream=2), 'abc', steps) is None
        for bad in [dict(sha='xyz', steps=steps), dict(sha='abc', steps=steps + [4050]),
                    dict(sha='abc', steps=list(range(400, 4001, 25)))]:
            try:
                p.cached(rs, bad['sha'], bad['steps'])
                raise AssertionError(f'invalid cached run accepted: {bad}')
            except ValueError:
                pass
        p2 = Pt.Protocol(d, 'demo', spec)
        p2.save(dict(rs, eps=1.0), dict(log=dict(step=steps), ckpt_sha256='abc'))
        try:
            p2.cached(dict(rs, eps=2.0), 'abc', steps)
            raise AssertionError('changed run spec accepted')
        except ValueError:
            pass


def test_ode_event_uses_teacher():
    """Item 3. With s = (1, 1) the half-time events are at C = 0.5 and D = 0.5, not 0.25."""
    from studies.induction_dynamics import model as m
    y0 = m.exp2_init()
    sol = m.solve_factors(y0, 400, s=np.array([1.0, 1.0]))
    for i in (0, 1):
        t = m.first_up(sol, i)
        c = m.coeffs(sol.sol(t))[i]
        assert abs(c - 0.5) < 1e-9, (i, t, c)
    sol25 = m.solve_factors(y0, 400, s=np.array([1.0, 1.0]), thresholds=0.25)
    assert m.first_up(sol25, 0) < m.first_up(sol, 0)
    # default teacher unchanged: s / 2 = 0.25
    a, b = m.solve_factors(y0, 250), m.solve_factors(y0, 250, thresholds=0.25)
    assert m.first_up(a, 1) == m.first_up(b, 1)


def test_step3_invalid_measurements():
    """Item 3. No stable alpha -> invalid, no alpha assigned, left out of success counts and counted as invalid;
    every held-out product zero -> invalid (no division by zero)."""
    from studies.induction_dynamics.seq import summarize as S
    alphas = ['0.001', '0.01', '0.1']
    blocks = S.ALL

    def rec(prod, J):
        return {b: dict(product_held_disc=prod[b], common={a: J[b] for a in alphas},
                        equal_norm={a: J[b] for a in alphas}) for b in blocks}

    P = {b: 1.0 + i for i, b in enumerate(blocks)}
    nom_rec = dict(products={b: dict(P=P[b]) for b in blocks}, nomination=dict(nominated='C', control='W1_7'))
    nom = dict(per_ckpt={'400': nom_rec, '800': nom_rec, '900': nom_rec})
    good = rec(P, P)
    unstable = rec(P, {b: 2 * P[b] for b in blocks})  # 100% error at every alpha
    zero = rec({b: 0.0 for b in blocks}, {b: 0.0 for b in blocks})
    out = S.step3(nom, dict(per_ckpt={'400': good, '800': unstable, '900': zero}))
    assert out['400']['valid'] and out['400']['alpha_used'] == '0.001'
    assert not out['800']['valid'] and out['800']['alpha_used'] is None and out['800']['nominee_top_equal_norm'] is None
    assert not out['900']['valid'] and 'zero' in out['900']['invalid_reason']
    c = S.counts(list(out.values()))
    assert c == dict(n=3, n_valid=1, n_invalid=2, nominee_top_equal_norm=int(out['400']['nominee_top_equal_norm']),
                     control_smaller=int(out['400']['control_smaller']), sign_agree=31, sign_n=31), c


def test_new_banks_valid():
    """The follow-up's banks (fresh fillers, held-out source position m* = 1 with its selection bank) are valid
    retrieval prompts with the same family structure; disc/held are unchanged by the m* parametrization."""
    import torch
    from studies.induction_dynamics.seq import probes as Pr
    from studies.induction_dynamics.seq import train as Tr
    from studies.lang import common as L
    proc = L.process(Tr.cfg(0))
    for w in ('fresh', 'pos1_select', 'pos1_held'):
        fam, x = Pr.bank(w)
        ms = int(fam['m_star'])
        flat = x.reshape(-1, 16)
        assert proc.valid(flat).all(), w
        am = proc.bayes(flat).argmax(1).reshape(-1, 4).numpy()
        assert (am[:, 0] == fam['B']).all() and (am[:, 1] == fam['E']).all() and (am[:, 2] == fam['F']).all()
        xn = x.numpy()
        assert (xn[:, 0, 2 * ms + 1] == fam['B']).all() and (xn[:, 1, 2 * ms + 1] == fam['E']).all()
        assert ((xn[:, 0] != xn[:, 2]).sum(1) == 2).all()
        assert (np.sort(xn[:, 0], 1) == np.sort(xn[:, 2], 1)).all()
    xd, xf = Pr.bank('disc')[1], Pr.bank('fresh')[1]
    assert (xd == xf).all(-1).all(-1).float().mean().item() < 0.01
    assert torch.equal(Pr.bank('disc')[1][:, :, 15], torch.full((2688, 4), Pr.V))


def test_all_block_rule():
    """The frozen all-block rule picks the largest s_b over all 31 blocks (not only the 11 candidates), and None
    when no s_b is positive."""
    from studies.induction_dynamics.seq import pulse as Pu
    prod = {Pu.name(b): dict(s=-1.0) for b in Pu.all_blocks()}
    prod['A_0']['s'], prod['C']['s'] = 3.0, 2.0  # A_0 is not a candidate
    assert Pu.nominate_all(prod)['nominated'] == 'A_0'
    prod['A_0']['s'] = prod['C']['s'] = -0.5
    assert Pu.nominate_all(prod)['nominated'] is None


def main():
    import torch
    torch.set_num_threads(1)
    tests = [v for k, v in globals().items() if k.startswith('test_')]
    failed = []
    for t in tests:
        try:
            t()
            print(f'pass  {t.__name__}', flush=True)
        except Exception:
            failed.append(t.__name__)
            print(f'FAIL  {t.__name__}\n{traceback.format_exc()}', flush=True)
    print(f'{len(tests) - len(failed)}/{len(tests)} passed')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
