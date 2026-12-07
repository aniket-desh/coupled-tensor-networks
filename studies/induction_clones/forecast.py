"""Forecasts from one fork checkpoint, computed before any arm is run from it.

    python -m studies.induction_clones.forecast --ckpt PATH --out F.json [--n_pred 8192] [--rtol 1e-6] [--t_end 250]

From the checkpoint alone (float64 copy of the float32 weights):
  - exact initial rates dC/dt(0), dD/dt(0) for gamma in {1/2, 1, 2} (prediction bank for L, discovery bank for C, D);
  - the reduced model (reduced.py): basis, and for each gamma the integrated flow with C, D (discovery bank) and the
    prediction-bank loss on a time grid, the first crossing of D* in gradient-flow time t;
  - the same with logits linearized at the checkpoint (baseline);
  - the initial-slope extrapolation t = (D* - D_0) / dD_gamma/dt(0) (baseline), with the rates on the large rate bank
    (262,144 draws, seed 70,005; on the 8,192-draw prediction bank the shared 'rest' term is dominated by sampling
    noise), and the same with the prediction bank's rates ('slope_extrap_pred', reported only).
Times are in gradient-flow time t; updates are t / eta for the preregistered constant SGD LR eta (analyze.py)."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from studies.induction_clones import clones as K
from studies.induction_clones import reduced as R
from studies.induction_dynamics.seq import train as Tr
from studies.rhm import train as T


def grid(t_end):
    """Readout times: every 0.5 to t = 50, then every 2.5 (the flows change fastest early)."""
    return sorted(set(np.round(np.concatenate([np.arange(0, min(50, t_end), 0.5),
                                               np.arange(50, t_end + 1e-9, 2.5)]), 6).tolist()) | {float(t_end)})


def forecast(ckpt, n_pred, rtol, t_end, method='LSODA', linear=True, gammas=K.GAMMAS, device='cpu', large=True):
    t0 = time.time()
    m32, _, _, ck = Tr.load(ckpt, 'cpu')
    m64 = K.clone(m32, 1.0).double().to(device)
    pred = K.pred_bank(ck['cfg'], n_pred)
    disc = K.probe_bank(K.DISC_SEED)
    red = R.Reduced(m64, pred, disc)
    slopes, _ = K.slopes(m64, red.pred, red.disc)
    slopes_large = K.large_slopes(m64, ck['cfg'], red.disc) if large else None
    out = dict(ckpt=str(ckpt), seed=ck['cfg']['seed'], r=ck['cfg']['r'], step0=ck['step'], n_pred=n_pred,
               pred_seed=K.PRED_SEED, disc_seed=K.DISC_SEED, d_star=K.D_STAR, rtol=rtol, atol=rtol * 1e-3,
               method=method, t_end=t_end, tol_basis=R.TOL, k=red.k, col_groups=red.col_groups,
               basis_info=red.basis_info, C0=red.C0, D0=red.D0, L0=red.L0, slopes=slopes, slopes_large=slopes_large,
               flows={}, linear={}, slope_extrap={}, slope_extrap_pred={})
    ts = grid(t_end)
    for gm in gammas:
        rate = slopes['rate_D'][str(gm)]  # on the prediction bank (the flow's own initial velocity)
        out['slope_extrap_pred'][str(gm)] = (K.D_STAR - red.D0) / rate if rate > 0 else None
        if slopes_large is not None:  # the baseline: rates on the large rate bank (PREREG section 5)
            rate = slopes_large['rate_D'][str(gm)]
            out['slope_extrap'][str(gm)] = (K.D_STAR - red.D0) / rate if rate > 0 else None
        for kind, lin in (('flows', False), ('linear', True)):
            if lin and not linear:
                continue
            t1 = time.time()
            sol, calls = R.integrate(red, gm, t_end, method=method, rtol=rtol, atol=rtol * 1e-3, linear=lin)
            rec = R.readout(red, sol, ts, linear=lin)
            rec.update(status=int(sol.status), message=sol.message, nfev=calls, seconds=time.time() - t1,
                       t_cross=R.crossing(rec['t'], rec['D'], K.D_STAR),
                       D_max=max(rec['D']), C_max=max(rec['C']))
            out[kind][str(gm)] = rec
            print(f"{Path(ckpt).parent.name} {kind} gamma {gm}: t_cross {rec['t_cross']} D_max/D* "
                  f"{rec['D_max'] / K.D_STAR:.3f} nfev {calls} {rec['seconds']:.0f}s", flush=True)
    with torch.no_grad():
        out['C0_score'], out['D0_score'] = (v.item() for v in K.cd(m64, K.probe_bank(K.SCORE_SEED)))
    out['seconds'] = time.time() - t0
    out['started_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t0))
    out['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    out['meta'] = dict(torch=torch.__version__, threads=torch.get_num_threads(), dtype='float64', device=device,
                       device_name=T.device_note(device))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--n_pred', type=int, default=8192)
    p.add_argument('--rtol', type=float, default=1e-6)
    p.add_argument('--t_end', type=float, default=250.0)
    p.add_argument('--no_linear', action='store_true')
    p.add_argument('--no_large', action='store_true', help='skip the large rate bank (convergence runs)')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    if out.exists():
        print('exists', out)
        return
    res = forecast(a.ckpt, a.n_pred, a.rtol, a.t_end, linear=not a.no_linear, device=a.device, large=not a.no_large)
    out.parent.mkdir(parents=True, exist_ok=True)
    T.dump(out, res)


if __name__ == '__main__':
    main()
