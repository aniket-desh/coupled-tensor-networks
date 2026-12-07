"""Pilot 2, step 4: paired branches from one early checkpoint. Usage (repository root):
    python -m studies.induction_attention.pilot2_branch --spec SPEC.json [--jobs N] [--root DIR]

SPEC.json (written and committed with the prediction before any branch runs) lists the branch points
[{"tag": ..., "step": ...}, ...], the frozen group ("freeze": parameter-name prefixes) and the horizon. For each
branch point two runs start from runs/induction_attention/pilot2/<tag>/ckpt_<step>.pt with its data-stream state
restored, so both see identical minibatches: "ctrl" trains every parameter, "frozen" keeps the named parameters
fixed. Same optimizer, lr and logging cadence as the trunk; light logging (C, D on the selection and discovery
banks, the gain); a branch stops at its horizon or once D_sel >= 0.4 has held for 10 logs.
Outputs: <root>/<tag>@<step>_<ctrl|frozen>/log.jsonl, meta.json, done.
"""
import argparse
import json
import os
from pathlib import Path

import torch

from .pilot2 import RUNS, train

BRANCHES = RUNS.parent / 'pilot2_branches'


def _trunk(job):
    """Fresh-seed trunk: train from initialization to the first log with D_sel >= trigger, checkpoint, stop."""
    torch.set_num_threads(1)
    name = f"attn2_s{job['seed']}_lr0.1_init1_exch"
    try:
        train('attn2', job['seed'], 0.1, 1.0, job['horizon'], True, out=RUNS / name, light=True, log_every=50,
              ckpt_below=-1.0, trigger=job['trigger'], fresh_eval=True)
    except Exception as e:
        (RUNS / 'failures_fresh.txt').open('a').write(f'{name}: {e!r}\n')


def _one(job):
    torch.set_num_threads(1)
    meta = json.load(open(RUNS / job['tag'] / 'meta.json'))
    name = f"{job['tag']}@{job['step']}_{job['arm']}"
    out = Path(job['root']) / name
    try:
        train(meta['model'], meta['seed'], meta['lr'], meta['init'], job['horizon'], meta['exch'], out=out,
              start=RUNS / job['tag'] / f"ckpt_{job['step']}.pt", freeze=job['freeze'] if job['arm'] == 'frozen' else (),
              tag=name, light=True, ckpt_below=-1.0, log_every=50, fresh_eval=job.get('fresh_eval', False))
    except Exception as e:
        (Path(job['root']) / 'failures.txt').open('a').write(f'{name}: {e!r}\n')
    prog = os.environ.get('ORCH_PROGRESS')
    if prog:
        Path(prog).write_text(f"{len(list(Path(job['root']).glob('*/done')))} of {job['n']} branches finished\n")


def main(spec, jobs, root):
    from multiprocessing import get_context
    S = json.load(open(spec))
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if 'trunk_seeds' in S:  # fresh trunks to the trigger
        assert all(100 <= s <= 119 for s in S['trunk_seeds'])
        work = [dict(seed=s, trigger=S['trigger'], horizon=S['trunk_horizon']) for s in S['trunk_seeds']]
        with get_context('spawn').Pool(jobs) as p:
            p.map(_trunk, work, chunksize=1)
        return
    work = [dict(tag=b['tag'], step=b['step'], arm=arm, freeze=S['freeze'], horizon=b.get('horizon', S['horizon']),
                 root=str(root), n=2 * len(S['branches']), fresh_eval=S.get('fresh_eval', False))
            for b in S['branches'] for arm in ('ctrl', 'frozen')]
    with get_context('spawn').Pool(jobs) as p:
        p.map(_one, work, chunksize=1)


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    ap.add_argument('--jobs', type=int, default=16)
    ap.add_argument('--root', default=str(BRANCHES))
    ap.add_argument('--export', default=None, help='copy logs and metadata to this folder and exit')
    ap.add_argument('--export_trunks', default=None, help='copy fresh-trunk logs and metadata to this folder and exit')
    a = ap.parse_args()
    if a.export_trunks:
        import shutil
        for d in RUNS.glob('attn2_s1[01][0-9]_lr0.1_init1_exch'):
            for f in ('log.jsonl', 'meta.json', 'trigger'):
                if (d / f).exists():
                    (Path(a.export_trunks) / d.name).mkdir(parents=True, exist_ok=True)
                    shutil.copy(d / f, Path(a.export_trunks) / d.name / f)
    elif a.export:
        import shutil
        for f in list(Path(a.root).glob('*/log.jsonl')) + list(Path(a.root).glob('*/meta.json')) + \
                list(Path(a.root).glob('*/done')) + list(Path(a.root).glob('failures.txt')):
            d = Path(a.export) / f.relative_to(a.root)
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, d)
    else:
        main(a.spec, a.jobs, a.root)
