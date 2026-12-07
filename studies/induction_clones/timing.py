"""Timing of the units of work at width 32 and 64 on a device (no result is used for anything but planning).

    python -m studies.induction_clones.timing --r 64 --device cuda --out F.json [--threads 4]

A fresh identity-init model of init seed 99 (no held-out seed): Adam updates (batch 256), plain SGD updates, one
scoring-bank C, D evaluation, one held-out cross-entropy evaluation (20,000 examples), and one float64 reduced-model
gradient on an 8,192-draw prediction bank."""
import argparse
import json
import time

import torch
import torch.nn.functional as F

from studies.induction_clones import clones as K
from studies.induction_dynamics.seq import train as Tr
from studies.lang import common as L
from studies.rhm import train as T


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--r', type=int, default=64)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--updates', type=int, default=200)
    p.add_argument('--out')
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    dev = a.device
    sync = torch.cuda.synchronize if dev.startswith('cuda') else (lambda: None)
    c = Tr.cfg(99, a.r)
    model, proc = L.build(c).to(dev), L.process(c)
    g = torch.Generator().manual_seed(1)
    out = dict(r=a.r, device=dev, device_name=T.device_note(dev), threads=a.threads)
    for name, opt in (('adam', torch.optim.Adam(model.parameters(), lr=1e-4)),
                      ('sgd', torch.optim.SGD(model.parameters(), lr=0.05))):
        t = time.time()
        for _ in range(a.updates):
            x, y = proc.sample_xy(T.BATCH, g)
            loss = F.cross_entropy(model(x.to(dev)), y.to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sync()
        out[f'ms_per_{name}_update'] = (time.time() - t) / a.updates * 1e3
    score = K.probe_bank(K.SCORE_SEED)
    t = time.time()
    with torch.no_grad():
        K.cd(model, score)
    sync()
    out['s_per_score_eval'] = time.time() - t
    import argparse as ap
    from studies.lang import train as LT
    xd, yd = LT.eval_sets(c['process'], ap.Namespace(n_diag=L.N_DIAG, n_test=L.N_TEST))['diag'][:2]
    t = time.time()
    with torch.no_grad():
        K.ce(model, xd.to(dev), yd.to(dev))
    sync()
    out['s_per_ce_eval'] = time.time() - t
    from studies.induction_clones import reduced as R
    m64 = K.clone(model, 1.0).double()
    t = time.time()
    red = R.Reduced(m64, K.pred_bank(c, 8192), score)
    sync()
    out['s_reduced_build'] = time.time() - t
    z = torch.zeros(red.k, dtype=torch.float64)
    red.loss_grad(z)
    t = time.time()
    for _ in range(5):
        red.loss_grad(z)
    sync()
    out['s_per_reduced_grad_8192'] = (time.time() - t) / 5
    t = time.time()
    red.cd(z)
    sync()
    out['s_per_reduced_cd_f64'] = time.time() - t
    if dev.startswith('cuda'):
        out['max_mem_gb'] = torch.cuda.max_memory_allocated() / 1e9
    print(json.dumps(out), flush=True)
    if a.out:
        T.dump(a.out, out)


if __name__ == '__main__':
    main()
