"""Part 3 of copy_transfer/BRIEF.md (exploratory): what does layer 1 compute at the later value position? Usage
(repository root, one thread):

    python -m studies.induction_attention.copy_keyswap      # -> copy_transfer/keyswap.json

On pilot 2's saved checkpoints of the exchangeable-sampler attn2 runs (development seeds 0-9, read-only), for every
prompt of the selection bank (tf2.exch_bank seed 2121, 1024 layouts x 2 query choices x 4 value assignments):

  swap      exchange the two source keys (key at p_m <-> key at p_o), keeping positions, values and the query token
            fixed; run the model on that prompt; take the residual stream after layer 1 at the later value position
            j = max(p_m, p_o) + 1 and patch it into the clean run at j only.
At j the visible prefix of the swapped prompt holds exactly the same two key identities as the clean one; only which key
sits immediately before j (and which sits further back) has changed. So a layer-1 state that encodes only the set of
keys seen so far gives no change in D, and one that encodes the predecessor's identity (key order) changes D.

  third     for scale, the pilot 2 patch at the same position: the predecessor key (at j - 1) replaced by a third key r.
  identity  the clean run patched with its own layer-1 state (must give exactly zero).

D = E[Z F]/2 is computed separately for the two query choices (the query equals the earlier or the later source's key)
and, within each, the two source orders of the layout (source a placed first or second), each cell holding whole
families of the four value assignments. Reported: D_clean, Delta D = D_clean - D_patched, and Delta D / D_clean, per
cell, at the first checkpoints with D_sel >= 0.0005, 0.002, 0.01 and 0.05 (onset) on pilot 2's logs.
"""
import json
from pathlib import Path

import numpy as np
import torch

from . import tf, tf2
from .copy_transfer import CT
from .pilot import scale_init
from .pilot2 import RUNS as P2RUNS, bank as p2bank

LOGS = Path(__file__).parent / 'pilot2' / 'retrain' / 'results' / 'pilot2'
LEVELS = (0.0005, 0.002, 0.01, 0.05)


def checkpoints(tag):
    R = [json.loads(l) for l in open(LOGS / tag / 'log.jsonl')]
    out = []
    for lv in LEVELS:
        r = next((r for r in R if r['sel_D'] >= lv and (P2RUNS / tag / f"ckpt_{r['step']}.pt").exists()), None)
        if r is not None:
            out.append((lv, r['step'], r['sel_D']))
    return out


def cell_D(F, bnk, mask):
    Z = bnk['vm'] - bnk['vo']
    return ((Z * F)[mask].mean() / 2).item()


def run(model, bnk, gen):
    toks, pm, po = bnk['toks'], bnk['pm'], bnk['po']
    n = len(toks)
    ar = torch.arange(n)
    late = torch.maximum(pm, po)
    j = late + 1
    NK = model.voc['keys'][1]
    sw = toks.clone()
    sw[ar, pm], sw[ar, po] = toks[ar, po], toks[ar, pm]
    r = tf2.other_key(toks[::8], pm[::8], po[::8], gen, NK).repeat_interleave(8)
    th = toks.clone()
    th[ar, late] = r
    with torch.no_grad():
        F0, tr0 = model(toks, trace=True)
        out = dict(clean=F0)
        for name, t in (('swap', sw), ('third', th), ('identity', toks)):
            h1 = model(t, trace=True)[1][0]['h'][ar, j] if name != 'identity' else tr0[0]['h'][ar, j]
            out[name] = model(toks, patch=(j, h1))
    # cells: query matches the later / earlier source; source order of the layout (a = the source the bank calls a)
    q_late = pm > po
    a_first = torch.where(bnk['qchoice'] == 0, pm < po, po < pm)
    cells = {'all': torch.ones(n, dtype=torch.bool)}
    for qn, qm in (('query=later', q_late), ('query=earlier', ~q_late)):
        cells[qn] = qm
        for on, om in (('a first', a_first), ('b first', ~a_first)):
            cells[f'{qn}, {on}'] = qm & om
    res = {}
    for cn, m in cells.items():
        Dc = cell_D(out['clean'], bnk, m)
        res[cn] = dict(n=int(m.sum()), D_clean=Dc, **{f'dD_{k}': Dc - cell_D(out[k], bnk, m)
                                                       for k in ('swap', 'third', 'identity')})
    return res


def main():
    torch.set_num_threads(1)
    bnk = p2bank('selection')
    out = dict(note=__doc__.split('\n\n')[1], levels=LEVELS, runs={})
    for s in range(10):
        tag = f'attn2_s{s}_lr0.1_init1_exch'
        meta = json.load(open(LOGS / tag / 'meta.json'))
        out['runs'][tag] = []
        for lv, step, D in checkpoints(tag):
            m = tf.build('attn2', meta['seed'])
            scale_init(m, meta['init'])
            m.load_state_dict(torch.load(P2RUNS / tag / f'ckpt_{step}.pt')['model'])
            res = run(m, bnk, torch.Generator().manual_seed(8))
            out['runs'][tag].append(dict(level=lv, step=step, t=step * meta['lr'], D_sel=D, cells=res))
            a = res['all']
            print(tag, lv, step, f"D={a['D_clean']:.4g} swap/D={a['dD_swap'] / a['D_clean']:.3f} "
                  f"third/D={a['dD_third'] / a['D_clean']:.3f} id={a['dD_identity']:.1e} | " +
                  ' '.join(f"{k}: {v['dD_swap'] / v['D_clean']:.2f}" for k, v in res.items() if ',' in k), flush=True)
        json.dump(out, open(CT / 'keyswap.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
