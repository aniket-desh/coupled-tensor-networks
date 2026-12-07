"""Stage 0: exact checks of the clone construction on development checkpoints (coordinator, 1 thread).

    PYTHONPATH=. python -m studies.induction_clones.checks [--ckpts 0:800 2:900] [--out results/stage0.json]

1. identical logits: clones gamma in {1/2, 2} and the rotation control against the original, on raw prompts from the
   prediction bank, the discovery bank, a held-out layout (designated source at pair 1, seq/probes.py 'pos1_held')
   and uniformly random token strings (any token, blank included, at any leaf: layouts never seen in training);
   float32 (as trained) and float64.
2. slope identity: dX_gamma/dt(0) = gamma^-2 S_A + gamma^2 S_B + S_rest for X = C, D, against central differences
   of X along an actual gradient step on the clone's own parameters (common batch: the prediction bank), float64.
3. SGD equivalence: 10 plain SGD steps (LR 0.1, batch 256, identical minibatches) on the actual clone, mapped back to
   the original coordinates, against SGD on the original with the step multiplied by M_gamma; the rotation control
   against ordinary SGD.  float64 and float32.
These are implementation checks: the slope identity is the chain rule, so its agreement is a check, not a finding."""
import argparse
import json
import time
from pathlib import Path

import torch

from studies.induction_clones import clones as K
from studies.induction_dynamics.seq import probes as Pr
from studies.induction_dynamics.seq import train as Tr
from studies.rhm import train as T

HERE = Path(__file__).resolve().parent


def ckpt_path(seed, step, r=32):
    return Tr.ROOT / 'runs/induction_dynamics/seq' / f'retrieval_tree{r}_s{seed}' / f'ckpt_{step}.pt'


def logits_check(model, prompts):
    out = {}
    Q = K.rotation(model.r)
    variants = {'gamma_0.5': K.clone(model, 0.5), 'gamma_2': K.clone(model, 2.0), 'rotation': K.rotate(model, Q)}
    dev = next(model.parameters()).device
    with torch.no_grad():
        for pname, x in prompts.items():
            x = x.to(dev)
            z0 = model(x)
            scale = z0.abs().max().item()
            out[pname] = dict(n=len(x), max_abs_logit=scale)
            for vname, m in variants.items():
                d = (m(x) - z0).abs().max().item()
                out[pname][vname] = dict(max_abs_diff=d, rel=d / scale)
    return out


def slope_check(m64, pred, disc, eps_list=(1e-2, 1e-3, 1e-4)):
    pred_s, _ = K.slopes(m64, pred, disc)
    out = dict(S_C=pred_s['S_C'], S_D=pred_s['S_D'], C0=pred_s['C0'], D0=pred_s['D0'], per_gamma={})
    for gm in K.GAMMAS:
        cl = K.clone(m64, gm)
        th = K.flat(cl)
        g = K.flat_grad(cl, K.ce(cl, *pred))  # the clone's own gradient: one SGD direction in its coordinates
        rec = dict(pred_C=pred_s['rate_C'][str(gm)], pred_D=pred_s['rate_D'][str(gm)], fd={})
        for eps in eps_list:
            vals = []
            for sgn in (1, -1):
                K.set_flat(cl, th - sgn * eps * g)
                with torch.no_grad():
                    C, D = K.cd(cl, disc)
                vals.append((C.item(), D.item()))
            K.set_flat(cl, th)
            fdC, fdD = (vals[0][0] - vals[1][0]) / (2 * eps), (vals[0][1] - vals[1][1]) / (2 * eps)
            # relative to the sum of the magnitudes of the three terms, so a rate near 0 (cancelling terms) is
            # not divided by ~0 (PREREG claim 1)
            sc = {X: gm ** -2 * abs(pred_s[f'S_{X}']['A']) + gm ** 2 * abs(pred_s[f'S_{X}']['B'])
                  + abs(pred_s[f'S_{X}']['rest']) for X in ('C', 'D')}
            rec['fd'][f'{eps:g}'] = dict(C=fdC, D=fdD, relerr_C=abs(fdC - rec['pred_C']) / sc['C'],
                                         relerr_D=abs(fdD - rec['pred_D']) / sc['D'], scale_C=sc['C'], scale_D=sc['D'])
        out['per_gamma'][str(gm)] = rec
    return out


def sgd_check(model, proc, xcheck, steps=10, lr=0.1, seed=12345):
    """Max deviation of parameters (original coordinates) and logits after `steps` identical minibatches."""
    dev = next(model.parameters()).device

    def batches():
        g = torch.Generator().manual_seed(seed)
        return [tuple(t.to(dev) for t in proc.sample_xy(T.BATCH, g)) for _ in range(steps)]
    bs = batches()
    out = {}
    Q = K.rotation(model.r, dtype=K.flat(model).dtype)
    for gm in (0.5, 2.0, 'rotation'):
        ref = K.flat(model).clone()
        orig = K.clone(model, 1.0)
        arm = K.rotate(model, Q) if gm == 'rotation' else K.clone(model, gm)
        mult = None if gm == 'rotation' else K.m_gamma(model, gm)
        for x, y in bs:
            K.sgd_step(orig, x, y, lr, mult)
            K.sgd_step(arm, x, y, lr)
        back = K.unrotate(arm, Q) if gm == 'rotation' else K.unclone(arm, gm)
        dth = (K.flat(back) - K.flat(orig)).abs().max().item()
        with torch.no_grad():
            z = orig(xcheck)
            dz = (arm(xcheck) - z).abs().max().item()
        out[str(gm)] = dict(max_abs_param_diff=dth, max_abs_param=K.flat(orig).abs().max().item(),
                            moved=(K.flat(orig) - ref).abs().max().item(), max_abs_logit_diff=dz,
                            max_abs_logit=z.abs().max().item())
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpts', nargs='+', default=['0:800', '5:800'])
    p.add_argument('--paths', nargs='+', help='checkpoint files (held-out forks) instead of --ckpts')
    p.add_argument('--slopes_only', action='store_true', help='only the slope identity (held-out checkpoints)')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--device', default='cpu')
    p.add_argument('--n_pred', type=int, default=4096)
    p.add_argument('--out', default=str(HERE / 'results' / 'stage0.json'))
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    res = dict(meta=dict(torch=torch.__version__, threads=a.threads, device=a.device, n_pred=a.n_pred,
                         tf32=torch.backends.cuda.matmul.allow_tf32), ckpts={})
    specs = a.paths or a.ckpts
    for spec in specs:
        t0 = time.time()
        if a.paths:
            m32, _, _, ck = Tr.load(spec, 'cpu')
            seed, step = ck['cfg']['seed'], ck['step']
        else:
            seed, step = map(int, spec.split(':'))
            m32, _, _, ck = Tr.load(ckpt_path(seed, step), 'cpu')
        m32 = m32.to(a.device)
        m64 = K.clone(m32, 1.0).double()
        pred = tuple(t.to(a.device) for t in K.pred_bank(ck['cfg'], a.n_pred))
        disc = K.probe_bank(K.DISC_SEED)
        g = torch.Generator().manual_seed(999)
        rand = torch.randint(0, Pr.V + 1, (4096, 16), generator=g)
        prompts = dict(pred=pred[0], disc=disc[1].reshape(-1, 16), pos1_held=Pr.bank('pos1_held')[1].reshape(-1, 16),
                       random_tokens=rand)
        rec = {} if a.slopes_only else dict(logits_f32=logits_check(m32, prompts), logits_f64=logits_check(m64, prompts))
        rec['slopes_f64'] = slope_check(m64, pred, disc)
        print(seed, step, 'slopes done', f'{time.time() - t0:.0f}s', flush=True)
        if a.slopes_only:
            res['ckpts'][f'r{ck["cfg"]["r"]}_s{seed}:{step}'] = rec
            continue
        proc = K.L.process(ck['cfg'])
        rec['sgd_f64'] = sgd_check(m64, proc, pred[0][:2048])
        rec['sgd_f32'] = sgd_check(m32, proc, pred[0][:2048])
        print(seed, step, 'sgd done', f'{time.time() - t0:.0f}s', flush=True)
        res['ckpts'][f'r{ck["cfg"]["r"]}_s{seed}:{step}' if a.paths else spec] = rec
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    T.dump(a.out, res)
    print(json.dumps(res, indent=1)[:6000])


if __name__ == '__main__':
    main()
