"""Protocol directories and validated run records for branch runs (follow-up audit item 2).

The first round's run.branch kept every run in one JSON per seed and skipped any `step_arm_stream` key it found,
even if the horizon, checkpoint, nomination, pulse or logging had changed since. Here each protocol (a fixed set of
rules: horizon, logging, optimizer, threshold, pulse recipe) has its own directory with a manifest, and every run is
its own file carrying the spec it was produced under. A cached run is accepted only if

  - the protocol's manifest spec equals the requested one (otherwise the directory is refused: use a new protocol),
  - the run's spec (seed, branch step, arm, stream, block, pulse recipe and size, optimizer) equals the requested one,
  - the checkpoint it branched from has the same SHA-256 as the one on disk now,
  - its logged steps equal the steps the protocol's cadence implies, ending at the expected terminal step.

A run that exists but fails any of these raises; it is never silently skipped or overwritten.

    layout:  <root>/<protocol>/manifest.json
             <root>/<protocol>/runs/s<seed>_<step0>_<arm>_<optimizer>_stream<j>.json
"""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


def canon(obj):
    return json.dumps(obj, sort_keys=True, default=str)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        return None


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f'{path}.tmp{os.getpid()}')
    with open(tmp, 'w') as f:
        json.dump(obj, f, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o))
    os.replace(tmp, path)


class Protocol:
    def __init__(self, root, name, spec):
        self.dir, self.name, self.spec = Path(root) / name, name, spec
        man = self.dir / 'manifest.json'
        if man.exists():
            old = json.load(open(man))['spec']
            if canon(old) != canon(spec):
                diff = sorted(k for k in set(old) | set(spec) if canon(old.get(k)) != canon(spec.get(k)))
                raise ValueError(f'protocol {self.dir} exists with a different spec (keys {diff}); '
                                 f'give the changed protocol a new name')
        else:
            dump(man, dict(protocol=name, spec=spec, created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                           commit=commit()))

    def key(self, run_spec):
        return (f"s{run_spec['seed']}_{run_spec['step0']}_{run_spec['arm']}_{run_spec['optimizer']}"
                f"_stream{run_spec['stream']}")

    def path(self, run_spec):
        return self.dir / 'runs' / f'{self.key(run_spec)}.json'

    def cached(self, run_spec, ckpt_sha, log_steps, max_refined=0):
        """The saved run if it exists and is valid; None if absent; raises if it exists but is not valid. log_steps
        are the steps the cadence implies; a run may also hold up to max_refined steps that its Logger inserted when
        refining the first crossing, listed in log['refined_steps']."""
        p = self.path(run_spec)
        if not p.exists():
            return None
        rec = json.load(open(p))
        bad = []
        if canon(rec.get('protocol_spec')) != canon(self.spec):
            bad.append('protocol spec differs')
        if canon(rec.get('run_spec')) != canon(run_spec):
            bad.append('run spec differs')
        if rec.get('ckpt_sha256') != ckpt_sha:
            bad.append('checkpoint identity differs')
        steps = rec.get('log', {}).get('step', [])
        refined = rec.get('log', {}).get('refined_steps', [])
        if (len(refined) > max_refined or sorted(set(steps) - set(refined)) != list(log_steps)
                or steps != sorted(steps) or not set(refined) <= set(steps)):
            bad.append(f'logged steps differ (terminal {steps[-1] if steps else None} vs {log_steps[-1]}, '
                       f'{len(steps)} vs {len(log_steps)} entries)')
        if bad:
            raise ValueError(f'{p}: cached run rejected: {bad}')
        return rec

    def save(self, run_spec, rec):
        dump(self.path(run_spec), dict(rec, protocol=self.name, protocol_spec=self.spec, run_spec=run_spec,
                                       commit=commit(), saved_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))

    def runs(self):
        return {p.stem: json.load(open(p)) for p in sorted((self.dir / 'runs').glob('*.json'))}
