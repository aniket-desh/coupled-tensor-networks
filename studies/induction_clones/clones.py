"""Function-identical clones of the 16-leaf retrieval TreeTN and the exact quantities around them.

The bond is the one joining the left eight-leaf subtree to the root: A = model.W[2][0] (the top-left fusion core,
A_{abc} with a the bond index into the root) and B = model.C (the root, B_{oab}). The designated source of the probe
families (pair m* = 3, leaves 6-7) is on A's side, the query (leaf 14) on the other side of the root.

Clone gamma:  A -> gamma A,  B -> B / gamma.  The logits are multilinear in the cores (ctn/tree.py: no biases, no
normalization), so every logit of every input is unchanged.  Rotation control:  A_{abc} -> sum_a' Q_{aa'} A_{a'bc},
B_{oab} -> sum_a' B_{oa'b} Q_{aa'} with Q orthogonal: also function-identical, and Euclidean gradient geometry is
preserved too, so plain SGD on it tracks ordinary SGD exactly (up to rounding).

SGD on clone gamma, mapped back to the original coordinates (A = A_gamma / gamma, B = gamma B_gamma), is SGD on the
original with the step on A multiplied by gamma^-2, on B by gamma^2 and on the rest by 1: the block-diagonal
multiplier M_gamma.  With S_b = -<grad_b D, grad_b L>, gradient flow gives dD_gamma/dt(0) = gamma^-2 S_A + gamma^2 S_B
+ S_rest, and the same for C.

Parameters are handled as one flat vector in model.parameters() order (A leaves, W[0], W[1], W[2], C); `layout`
gives the index ranges of the three groups.  Analysis runs in float64 on a copy of the float32 checkpoint."""
import copy

import torch
import torch.nn.functional as F

from studies.induction_dynamics.seq import probes as Pr
from studies.lang import common as L

GAMMAS = (0.5, 1.0, 2.0)
GROUPS = ('A', 'B', 'rest')
ROT_SEED = 80_001
# Banks (named here, preregistered in PREREG.md); none is reused across roles, none overlaps earlier rounds' banks.
SELECT_SEED, DISC_SEED, SCORE_SEED = 70_001, 70_002, 70_003  # probe families at m* = 3 (seq/probes.py)
PRED_SEED = 70_004                                           # prediction bank: draws from the training process
RATE_SEED, N_RATE = 70_005, 262_144                          # rate bank: the initial rates only (PREREG section 5)
D_STAR = 1.2575999  # D_Bayes / 2 on the probe families (identical on every bank; checked in checks.py)


# ---------------------------------------------------------------------------------------------- the bond and groups
def layout(model):
    """{'A': slice, 'B': slice} of the flat parameter vector, and the total size.  W[2] has shape (2, r, r, r), so its
    first r^3 entries in flat order are W[2][0]."""
    off, out = 0, {}
    for name, p in model.named_parameters():
        if name == 'W.2':
            out['A'] = slice(off, off + p[0].numel())
        if name == 'C':
            out['B'] = slice(off, off + p.numel())
        off += p.numel()
    assert set(out) == {'A', 'B'}, 'expected a 16-leaf TreeTN (W.2 and C)'
    return out, off


def group_ids(model):
    """Long tensor over the flat vector: 0 for A, 1 for B, 2 for the rest."""
    lay, P = layout(model)
    g = torch.full((P,), 2, dtype=torch.long)
    g[lay['A']], g[lay['B']] = 0, 1
    return g


def m_gamma(model, gamma, dtype=torch.float64):
    """Diagonal of M_gamma: gamma^-2 on A, gamma^2 on B, 1 on the rest."""
    return torch.tensor([gamma ** -2, gamma ** 2, 1.0], dtype=dtype)[group_ids(model)]


def clone(model, gamma):
    m = copy.deepcopy(model)
    with torch.no_grad():
        m.W[2][0].mul_(gamma)
        m.C.div_(gamma)
    return m


def unclone(model, gamma):
    """A clone's parameters in the original coordinates (the inverse map)."""
    return clone(model, 1.0 / gamma)


def rotation(r, seed=ROT_SEED, dtype=torch.float64):
    """A seeded Haar-random orthogonal r x r matrix (QR of a Gaussian, signs fixed)."""
    g = torch.Generator().manual_seed(seed)
    q, rr = torch.linalg.qr(torch.randn(r, r, generator=g, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(rr))).to(dtype)


def rotate(model, Q):
    m = copy.deepcopy(model)
    Q = Q.to(m.C)
    with torch.no_grad():
        m.W[2][0].copy_(torch.einsum('ia,abc->ibc', Q, m.W[2][0]))
        m.C.copy_(torch.einsum('oab,ia->oib', m.C, Q))
    return m


def unrotate(model, Q):
    return rotate(model, Q.T.contiguous())


# ---------------------------------------------------------------------------------------------- flat vectors
def flat(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def set_flat(model, v):
    with torch.no_grad():
        torch.nn.utils.vector_to_parameters(v.to(next(model.parameters()).dtype), model.parameters())


def flat_grad(model, scalar, retain=False):
    gs = torch.autograd.grad(scalar, list(model.parameters()), retain_graph=retain)
    return torch.cat([g.reshape(-1) for g in gs])


# ---------------------------------------------------------------------------------------------- banks and readouts
def probe_bank(seed):
    fam = Pr.families(seed, Pr.M_STAR)
    return fam, Pr.render(fam)


def pred_bank(cfg, n, seed=PRED_SEED):
    """n draws (x, y) from the training process, from a CPU generator seeded `seed` (retrieval batches don't depend on
    pseed, so every model seed shares the bank)."""
    proc = L.process(cfg)
    g = torch.Generator().manual_seed(seed)
    xs, ys = [], []
    for i in range(0, n, 8192):
        x, y = proc.sample_xy(min(8192, n - i), g)
        xs.append(x), ys.append(y)
    return torch.cat(xs), torch.cat(ys)


def ce(model, x, y, chunk=8192):
    """Mean cross-entropy (keeps the graph)."""
    tot = 0.0
    for i in range(0, len(x), chunk):
        tot = tot + F.cross_entropy(model(x[i:i + chunk]), y[i:i + chunk], reduction='sum')
    return tot / len(x)


def cd(model, bank):
    """Differentiable (C, D) on a probe bank (fam, x)."""
    fam, x = bank
    out = Pr.CD(model, fam, x)
    return out['C'], out['D']


def slopes(model, pred, disc):
    """Per-group S_b = -<grad_b X, grad_b L> for X = C, D, with L on the prediction bank and C, D on the discovery
    bank, and the predicted dC/dt(0), dD/dt(0) of each clone.  Also returns the flat gradients."""
    gL = flat_grad(model, ce(model, *pred))
    gid = group_ids(model).to(gL.device)
    C, D = cd(model, disc)
    gC = flat_grad(model, C, retain=True)
    gD = flat_grad(model, D)
    out = dict(C0=C.item(), D0=D.item())
    for name, g in (('C', gC), ('D', gD)):
        S = [-(g[gid == k] * gL[gid == k]).sum().item() for k in range(3)]
        out[f'S_{name}'] = dict(zip(GROUPS, S))
        out[f'rate_{name}'] = {str(gm): gm ** -2 * S[0] + gm ** 2 * S[1] + S[2] for gm in GAMMAS}
    return out, dict(L=gL, C=gC, D=gD)


def large_bank_grad(model, cfg, n=N_RATE, seed=RATE_SEED, chunk=8192):
    """grad of the mean cross-entropy over n fresh draws from the training process (CPU generator `seed`),
    accumulated chunk by chunk so memory stays at one chunk's graph."""
    proc = L.process(cfg)
    g = torch.Generator().manual_seed(seed)
    dev = next(model.parameters()).device
    tot, Lsum = None, 0.0
    for i in range(0, n, chunk):
        x, y = proc.sample_xy(min(chunk, n - i), g)
        Lc = F.cross_entropy(model(x.to(dev)), y.to(dev), reduction='sum')
        gc = flat_grad(model, Lc)
        tot = gc if tot is None else tot + gc
        Lsum += Lc.item()
    return tot / n, Lsum / n


def large_slopes(model, cfg, disc, n=N_RATE, seed=RATE_SEED):
    """S_b and the clone rates of C and D (as `slopes`) with grad L on the large rate bank."""
    gL, L0 = large_bank_grad(model, cfg, n, seed)
    gid = group_ids(model).to(gL.device)
    C, D = cd(model, disc)
    gC = flat_grad(model, C, retain=True)
    gD = flat_grad(model, D)
    out = dict(n=n, seed=seed, L0=L0, C0=C.item(), D0=D.item())
    for name, g in (('C', gC), ('D', gD)):
        S = [-(g[gid == k] * gL[gid == k]).sum().item() for k in range(3)]
        out[f'S_{name}'] = dict(zip(GROUPS, S))
        out[f'rate_{name}'] = {str(gm): gm ** -2 * S[0] + gm ** 2 * S[1] + S[2] for gm in GAMMAS}
    return out


# ---------------------------------------------------------------------------------------------- SGD
def sgd_step(model, x, y, lr, mult=None):
    """One plain SGD step on the minibatch's mean cross-entropy; `mult` (flat, optional) multiplies the step per
    coordinate (M_gamma).  Returns the loss before the step."""
    loss = F.cross_entropy(model(x), y)
    g = flat_grad(model, loss)
    step = lr * g if mult is None else lr * mult.to(g) * g
    set_flat(model, flat(model) - step)
    return loss.item()
