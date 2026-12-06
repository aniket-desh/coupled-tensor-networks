"""Block gradients, the nomination rule and restricted pulses for Experiment 6 (brief, Section 7 and Exp. 6 steps 2-3).

Parameterization (ctn/tree.py, untied TreeTN, n = 16 leaves): A (16, 9, r) leaf embeddings, W[0] (8, r, r, r),
W[1] (4, r, r, r), W[2] (2, r, r, r) fusion cores of levels 1-3, C (8, r, r) root core; logits z = C(zL, zR) with no
bias or nonlinearity. A block is one node's slice of these tensors: ('A', i) is leaf i's embedding table, ('W1', k)
level-1 node k (leaves 2k, 2k+1), ('W2', k) level-2 node k (leaves 4k..4k+3), ('W3', k) level-3 node k
(leaves 8k..8k+7), ('C',) the root. 31 blocks in all.

Candidates (the designated pair is m* = 3 on leaves 6, 7; the query is leaf 14):
  source side  A6 (designated key leaf), A7 (designated value leaf), W1_3, W2_1, W3_0
  query side   A14 (query leaf), A15 (blank leaf), W1_7, W2_3, W3_1
  root         C
The two paths meet only at the root. All 31 blocks are computed and reported; nomination is among the candidates.
Size classes: leaf (9 r), fusion (r^3), root (8 r^2).

Nomination (declared before any pulse): P_b = <grad_b C_disc, grad_b D_disc> on the discovery bank, in float64.
  nominated  = the candidate with the largest P_b (must be > 0; if no candidate has P_b > 0, nothing is nominated and
               step 4 runs only the control and ordinary arms, reported as "no positive block").
  control    = among candidates of the nominated block's size class, the one with the smallest |P_b|; if that class
               has a single member (the root), the fusion candidate with the smallest |P_b|.
Predictions saved with the nomination: sign(P_b) for every block, the ranking by P_b, and the equal-norm score
s_b = P_b / ||grad_b C_disc|| (first-order change in D per unit update norm along grad_b C_disc).

Radial part. The logits are linear in every block (each core appears once in the contraction; a leaf table enters
through one row), and C, D are linear in the logits, so <theta_b, grad_b C> = C and <theta_b, grad_b D> = D exactly
(Euler). The component of the gradients along theta_b therefore contributes P_rad = C D / ||theta_b||^2 to P_b: a
pure rescaling of every logit (a temperature change), largest for small-norm blocks and absent while D ~ 0. We
report P_rad and P_perp = P_b - P_rad, the gauge-invariant Q_b = P_b ||theta_b||^2 (unchanged when theta_b is
scaled by g and the gradient by 1/g; its radial part is C D for every block), and a secondary nomination by P_perp.

Pulses use the discovery gradient g_b = grad_b C_disc, extended by zeros off the block:
  common step     theta_b += h g_b with h = alpha / ||grad C_disc|| (full-parameter norm), the same h for every block
  equal norm      theta_b += alpha g_b / ||g_b||
The finite-difference check J_b(h) = [D_held(theta + h g_b) - D_held(theta - h g_b)] / 2h -> <grad_b D_held, g_b>."""
import torch

from studies.induction_dynamics.seq import probes as Pr

SOURCE = (('A', 6), ('A', 7), ('W1', 3), ('W2', 1), ('W3', 0))
QUERY = (('A', 14), ('A', 15), ('W1', 7), ('W2', 3), ('W3', 1))
ROOT = (('C',),)
CANDIDATES = SOURCE + QUERY + ROOT


def all_blocks():
    return ([('A', i) for i in range(16)] + [('W1', k) for k in range(8)] + [('W2', k) for k in range(4)]
            + [('W3', k) for k in range(2)] + [('C',)])


def name(b):
    return '_'.join(map(str, b)) if len(b) > 1 else b[0]


def size_class(b):
    return {'A': 'leaf', 'C': 'root'}.get(b[0], 'fusion')


def tensor(model, b):
    """(parameter, index) of a block; parameter[index] is the block's slice."""
    if b[0] == 'A':
        return model.A, b[1]
    if b[0] == 'C':
        return model.C, slice(None)
    return model.W[int(b[0][1]) - 1], b[1]


def grads(model, fam, x):
    """C, D on a bank and their gradients, {param name: tensor} for each."""
    params = dict(model.named_parameters())
    out = Pr.CD(model, fam, x)
    gC = torch.autograd.grad(out['C'], list(params.values()), retain_graph=True)
    gD = torch.autograd.grad(out['D'], list(params.values()))
    pid = {id(p): k for k, p in params.items()}
    return out['C'].item(), out['D'].item(), dict(zip(params, gC)), dict(zip(params, gD)), pid


def block_view(g, pid, model, b):
    p, idx = tensor(model, b)
    return g[pid[id(p)]][idx]


def products(model, gC, gD, pid, blocks=None):
    """{block name: dict(P = <gC_b, gD_b>, normC = ||gC_b||, s = P / normC, theta2 = ||theta_b||^2,
    radC = <theta_b, gC_b>, radD = <theta_b, gD_b> (= C, D by Euler), P_rad, P_perp, Q = P theta2, cls)}."""
    out = {}
    for b in blocks or all_blocks():
        c, d = block_view(gC, pid, model, b), block_view(gD, pid, model, b)
        p, idx = tensor(model, b)
        th = p[idx].detach()
        P, nc, t2 = (c * d).sum().item(), c.norm().item(), (th ** 2).sum().item()
        rc, rd = (th * c).sum().item(), (th * d).sum().item()
        out[name(b)] = dict(P=P, normC=nc, s=P / nc if nc > 0 else 0.0, theta2=t2, radC=rc, radD=rd,
                            P_rad=rc * rd / t2, P_perp=P - rc * rd / t2, Q=P * t2, cls=size_class(b))
    return out


def nominate(prod, key='P'):
    """The declared rule (module docstring) applied to products() over all blocks, by `key` ('P' primary, 'P_perp'
    secondary); returns a dict to save."""
    cand = {name(b): prod[name(b)] for b in CANDIDATES}
    nom = max(cand, key=lambda k: cand[k][key])
    if cand[nom][key] <= 0:
        nom = None
    cls = cand[nom]['cls'] if nom else 'fusion'
    pool = [k for k in cand if cand[k]['cls'] == cls and k != nom] or [k for k in cand if cand[k]['cls'] == 'fusion']
    ctrl = min(pool, key=lambda k: abs(cand[k][key]))
    return dict(key=key, nominated=nom, control=ctrl, rank=sorted(cand, key=lambda k: -cand[k][key]),
                rank_s=sorted(cand, key=lambda k: -cand[k]['s']),
                sign={k: (v[key] > 0) - (v[key] < 0) for k, v in prod.items()})


def nominate_all(prod):
    """The all-block rule, frozen in the follow-up audit (2026-12-06) before any seed-3..7 nomination existed:
    rank all 31 blocks by the discovery equal-norm score s_b = P_b / ||grad_b C_disc|| (the first-order change in
    D per unit update norm along grad_b C_disc) and nominate the largest, which must be > 0 (otherwise None).
    It was chosen after looking at seeds 0-2 (9/9 there against the held-out equal-norm winner over all 31 blocks),
    so only seeds 3-7 test it."""
    best = max(prod, key=lambda k: prod[k]['s'])
    return dict(key='s', pool='all 31 blocks', nominated=best if prod[best]['s'] > 0 else None,
                rank_s=sorted(prod, key=lambda k: -prod[k]['s']))


@torch.no_grad()
def apply(model, b, direction, step):
    """theta_b += step * direction_b (direction: {param name: full-size tensor}); returns the update norm."""
    pid = {id(p): k for k, p in model.named_parameters()}
    p, idx = tensor(model, b)
    d = direction[pid[id(p)]][idx]
    p[idx] += step * d
    return step * d.norm().item()


def fd_response(model, b, gC, fam_held, x_held, h):
    """J_b(h): central difference of D_held along the block-restricted discovery gradient (model restored after)."""
    p, idx = tensor(model, b)
    keep = p[idx].detach().clone()
    vals = []
    for s in (h, -h):
        apply(model, b, gC, s)
        with torch.no_grad():
            vals.append(Pr.CD(model, fam_held, x_held)['D'].item())
            p[idx] = keep
    return (vals[0] - vals[1]) / (2 * h)
