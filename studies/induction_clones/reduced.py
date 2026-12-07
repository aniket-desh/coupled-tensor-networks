"""The nine-coordinate reduced model of BRIEF.md section 3, its linearized-logit variant, and the forecasts.

At the original checkpoint theta_0 (float64):
  grad L on the prediction bank (draws from the training process, cross-entropy), grad C and grad D on the discovery
  bank.  Within each group b in (A, B, rest), the restricted vectors grad_b L, grad_b C, grad_b D are orthonormalized
  in that order (Gram-Schmidt, applied twice); a vector whose residual norm is below TOL times its own norm is dropped.
  The surviving vectors, each supported in one group, are the columns of U (P x k, k <= 9).  U is built once per
  checkpoint and shared by every clone.
Reduced flow for clone gamma, in the original coordinates theta(z) = theta_0 + U z, z(0) = 0:
  dz/dt = -(U^T M_gamma U) grad_z L_pred(theta_0 + U z),
  where U^T M_gamma U is diagonal (each column lives in one group) and L_pred is the actual TreeTN contraction and
  softmax cross-entropy on the prediction bank.  Since grad_b L lies in span(U_b) for every group, the initial velocity
  U dz/dt(0) = -M_gamma grad L(theta_0) is exact.
Linearized variant (baseline): logits on both banks replaced by their first-order expansion in z at theta_0, so
  D(z) = D_0 + (U^T grad D) . z and L_pred(z) = CE(logits_0 + J z).
Time is gradient-flow time t; SGD at constant LR eta after k updates is compared at t = eta k."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.integrate import solve_ivp
from torch.func import functional_call, jvp

from studies.induction_clones import clones as K
from studies.induction_dynamics.seq import probes as Pr

TOL = 1e-6


def basis(model, gL, gC, gD, tol=TOL):
    """U (P x k) and the group and source of each column, plus the residual ratios of dropped vectors."""
    gid = K.group_ids(model).to(gL.device)
    cols, info = [], []
    for k, gname in enumerate(K.GROUPS):
        mask = gid == k
        Q = []
        for src, g in (('L', gL), ('C', gC), ('D', gD)):
            v = g[mask]
            w = v.clone()
            for _ in range(2):
                for q in Q:
                    w = w - (q @ w) * q
            ratio = (w.norm() / v.norm()).item() if v.norm() > 0 else 0.0
            info.append(dict(group=gname, source=src, residual_ratio=ratio, kept=ratio > tol))
            if ratio > tol:
                Q.append(w / w.norm())
        for q in Q:
            u = torch.zeros_like(gL)
            u[mask] = q
            cols.append(u)
    U = torch.stack(cols, 1)
    groups = [d['group'] for d in info if d['kept']]
    return U, groups, info


class Reduced:
    """theta_0, U and the banks of one checkpoint; evaluates the reduced loss, gradient and C, D at any z."""

    def __init__(self, model64, pred, disc, tol=TOL):
        self.model = model64
        self.dev = next(model64.parameters()).device
        pred = tuple(t.to(self.dev) for t in pred)
        disc = (disc[0], disc[1].to(self.dev))
        self.pred, self.disc = pred, disc
        self.names = [n for n, _ in model64.named_parameters()]
        self.shapes = [p.shape for _, p in model64.named_parameters()]
        self.th0 = K.flat(model64)
        self.L0 = K.ce(model64, *pred)
        gL = K.flat_grad(model64, self.L0)
        C, D = K.cd(model64, disc)
        gC = K.flat_grad(model64, C, retain=True)
        gD = K.flat_grad(model64, D)
        self.C0, self.D0, self.L0 = C.item(), D.item(), self.L0.item()
        self.grads = dict(L=gL, C=gC, D=gD)
        self.U, self.col_groups, self.basis_info = basis(model64, gL, gC, gD, tol)
        self.k = self.U.shape[1]
        self.gid_col = torch.tensor([K.GROUPS.index(g) for g in self.col_groups])
        # linearization: gradients of C, D along the columns, and the logit Jacobian on the prediction bank
        self.uC, self.uD = self.U.T @ gC, self.U.T @ gD
        self._J = None

    def params(self, z):
        th = self.th0 + self.U @ z
        out, off = {}, 0
        for n, s in zip(self.names, self.shapes):
            m = int(np.prod(s))
            out[n] = th[off:off + m].view(s)
            off += m
        return out

    def logits(self, z, x, chunk=8192):
        p = self.params(z)
        return torch.cat([functional_call(self.model, p, (x[i:i + chunk],)) for i in range(0, len(x), chunk)])

    def mdiag(self, gamma):
        return torch.tensor([gamma ** -2, gamma ** 2, 1.0], dtype=torch.float64)[self.gid_col].to(self.dev)

    def loss_grad(self, z):
        z = z.detach().to(self.dev).requires_grad_(True)
        L = F.cross_entropy(self.logits(z, self.pred[0]), self.pred[1])
        g, = torch.autograd.grad(L, z)
        return L.item(), g

    def cd(self, z):
        z = z.to(self.dev)
        fam, x = self.disc
        with torch.no_grad():
            lg = self.logits(z, x.reshape(-1, 16)).reshape(x.shape[0], 4, -1)
            r = Pr.readout(Pr.margins(lg, fam))
        return r['C'].item(), r['D'].item()

    def pred_loss(self, z):
        z = z.to(self.dev)
        with torch.no_grad():
            return F.cross_entropy(self.logits(z, self.pred[0]), self.pred[1]).item()

    # ------------------------------------------------------------------ linearized logits
    def J(self):
        """d logits / dz on the prediction bank, (N, O, k), by forward-mode JVPs along each column."""
        if self._J is None:
            x = self.pred[0]
            z0 = torch.zeros(self.k, dtype=torch.float64, device=self.dev)
            cols = []
            for i in range(self.k):
                e = torch.zeros(self.k, dtype=torch.float64, device=self.dev)
                e[i] = 1.0
                # forward-mode JVP in chunks of 1,024 draws (the same numbers as one pass; bounded GPU memory)
                t = torch.cat([jvp(lambda z: self.logits(z, x[i:i + 1024]), (z0,), (e,))[1].detach()
                               for i in range(0, len(x), 1024)])
                cols.append(t)
            with torch.no_grad():
                self.z_lin0 = self.logits(z0, x)
            self._J = torch.stack(cols, -1)
        return self._J

    def lin_loss_grad(self, z):
        J = self.J()
        z = z.to(self.dev)
        lg = self.z_lin0 + J @ z
        p = torch.softmax(lg, 1)
        p[torch.arange(len(p)), self.pred[1]] -= 1.0
        g = torch.einsum('no,nok->k', p, J) / len(p)
        return F.cross_entropy(self.z_lin0 + J @ z, self.pred[1]).item(), g

    def lin_cd(self, z):
        z = z.to(self.dev)
        return self.C0 + (self.uC @ z).item(), self.D0 + (self.uD @ z).item()


def integrate(red, gamma, t_end, method='RK45', rtol=1e-6, atol=1e-9, linear=False, max_step=np.inf):
    """Solve the reduced flow on [0, t_end]; returns scipy's solution (dense output) and the number of RHS calls."""
    m = red.mdiag(gamma)
    fn = red.lin_loss_grad if linear else red.loss_grad
    calls = [0]

    def rhs(t, z):
        calls[0] += 1
        _, g = fn(torch.from_numpy(z).to(red.dev))
        return (-m * g).cpu().numpy()

    sol = solve_ivp(rhs, (0.0, t_end), np.zeros(red.k), method=method, rtol=rtol, atol=atol, dense_output=True,
                    max_step=max_step)
    return sol, calls[0]


def readout(red, sol, ts, linear=False):
    """C, D (discovery bank) and the prediction-bank loss along the solution at times ts."""
    C, D, Lp, Z = [], [], [], []
    for t in ts:
        z = torch.from_numpy(sol.sol(t))
        c, d = red.lin_cd(z) if linear else red.cd(z)
        C.append(c), D.append(d), Z.append(z.tolist())
        Lp.append(red.lin_loss_grad(z)[0] if linear else red.pred_loss(z))
    return dict(t=list(ts), C=C, D=D, L_pred=Lp, z=Z)


def crossing(ts, ys, thr):
    """First time ys reaches thr, linearly interpolated between the straddling grid points; None if never."""
    for i, y in enumerate(ys):
        if y >= thr:
            if i == 0:
                return ts[0]
            t0, t1, y0, y1 = ts[i - 1], ts[i], ys[i - 1], y
            return t0 + (thr - y0) / (y1 - y0) * (t1 - t0)
    return None
