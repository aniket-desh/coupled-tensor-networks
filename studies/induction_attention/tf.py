"""Stage 4: an ordinary attention-only transformer on raw token sequences, its readouts and the local growth law.

Task (two competing sources). A sequence of L tokens holds two key-value pairs at random non-overlapping positions,
fillers everywhere else, and at the last position a query equal to one of the two keys:

    ... k_m v_m ... k_o v_o ... q = k_m          (order, positions and lag random)

Keys k_m != k_o are drawn from NK key tokens, fillers from NF filler tokens, values from {B, E} with signs
v = -1 (B), +1 (E), independently for the two sources. The label is the matching value y = v_m.

Output and objective (followup BRIEF section 4, consistent with the bridge). The model's scalar output is the margin
F = z_E - z_B at the last position, trained with half-MSE (1/2) E[(F - y)^2] by plain SGD. With X = v_m + v_o and
Z = v_m - v_o, y = X/2 + Z/2, E[X^2] = E[Z^2] = 2 and XZ = 0, so for C = E[X F]/2 and D = E[Z F]/2
(the projections on the two orthogonal functions), half-MSE = e_C^2 + e_D^2 + (1/2) E[r^2] with e = (0.5, 0.5) - (C, D)
and r the part of F orthogonal to X and Z. This is the two-source normalization of the bridge, so the local law
D ~ g u w (balanced small u, w) grows at lambda = 4 s_D g = 2 g in gradient-flow time t = eta * steps.

C and D are measured on families: one base prompt with all four (v_m, v_o) assignments, so value-independent parts
of F cancel exactly within a family and the only noise is the sampling of families.

Models (no MLPs, no LayerNorm, causal softmax attention, one head per layer, learned absolute positions):
  attn2   two layers on raw tokens: the model under test.
  attn1   one layer: the comparator. It cannot read a value's predecessor, so selective copying should stay near 0.
  shift1  one layer whose input at position j also contains a learned embedding of token j-1: the supplied
          shifted-key positive control (predecessor routing built in).
The matching head is the last layer's head. Its score bilinear form is M = W_Q W_K^T / sqrt(d_h).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn

TASK = dict(L=12, NK=24, NF=24)


def vocab(task=TASK):
    NK, NF = task['NK'], task['NF']
    return dict(V=NK + NF + 2, B=NK + NF, E=NK + NF + 1, keys=(0, NK), fillers=(NK, NK + NF))


# ------------------------------------------------------------------ data
def sample(n, gen, device='cpu', task=TASK, families=False, exch=False):
    """n prompts (or n families of 4 prompts). Returns tokens (N, L), v_m, v_o (N,) in {-1, +1}, and positions.
    gen: a torch.Generator on `device`. Families repeat each base prompt with (v_m, v_o) in
    (+,+), (+,-), (-,+), (-,-).
    exch=False is pilot 1's sampler (the matching pair is placed first, so an edge position has 8 legal partners and an
    interior one 7, and the two roles are distinguishable from position alone: D = 1/1200 for a key-blind Bayes
    predictor, pilot2_step0.py). exch=True (pilot 2) places the two sources the same way and then lets a fair coin
    choose which of them matches the query, so (p_m, p_o) is exchangeable. exch=False leaves the random stream as it
    was, so pilot 1 regenerates exactly."""
    L, NK, NF = task['L'], task['NK'], task['NF']
    voc = vocab(task)
    kw = dict(generator=gen, device=device)
    # key positions: p_m uniform on [0, L-3]; p_o uniform on the positions whose pair does not overlap p_m's
    pos = torch.arange(L - 2, device=device)
    pm = torch.randint(0, L - 2, (n,), **kw)
    ok = (pos[None] - pm[:, None]).abs() >= 2
    po = torch.where(ok, torch.rand(n, L - 2, **kw), torch.full((n, L - 2), -1.0, device=device)).argmax(1)
    if exch:  # fair coin: swap the roles of the two placed sources
        c = torch.rand(n, **kw) < 0.5
        pm, po = torch.where(c, po, pm), torch.where(c, pm, po)
    km = torch.randint(0, NK, (n,), **kw)
    ko = (km + torch.randint(1, NK, (n,), **kw)) % NK
    toks = torch.randint(NK, NK + NF, (n, L), **kw)
    ar = torch.arange(n, device=device)
    toks[ar, pm], toks[ar, po], toks[:, L - 1] = km, ko, km
    if families:
        vm = torch.tensor([1, 1, -1, -1], device=device).repeat(n)
        vo = torch.tensor([1, -1, 1, -1], device=device).repeat(n)
        toks, pm, po = toks.repeat_interleave(4, 0), pm.repeat_interleave(4), po.repeat_interleave(4)
    else:
        vm = torch.randint(0, 2, (n,), **kw) * 2 - 1
        vo = torch.randint(0, 2, (n,), **kw) * 2 - 1
    ar = torch.arange(len(toks), device=device)
    toks[ar, pm + 1] = torch.where(vm > 0, voc['E'], voc['B'])
    toks[ar, po + 1] = torch.where(vo > 0, voc['E'], voc['B'])
    return dict(toks=toks, vm=vm.double(), vo=vo.double(), pm=pm, po=po)


# ------------------------------------------------------------------ model
class AttnOnly(nn.Module):
    def __init__(self, n_layers, d=64, dh=32, shift=False, task=TASK):
        super().__init__()
        voc = vocab(task)
        self.n_layers, self.d, self.dh, self.shift, self.voc = n_layers, d, dh, shift, voc
        nrm = lambda *s, std: nn.Parameter(torch.randn(*s) * std)
        self.E = nrm(voc['V'], d, std=d ** -0.5)
        self.P = nrm(task['L'], d, std=d ** -0.5)
        if shift:  # embedding of the previous token (row V stands for "no previous token" at position 0)
            self.Eprev = nrm(voc['V'] + 1, d, std=d ** -0.5)
        self.WQ = nn.ParameterList([nrm(d, dh, std=d ** -0.5) for _ in range(n_layers)])
        self.WK = nn.ParameterList([nrm(d, dh, std=d ** -0.5) for _ in range(n_layers)])
        self.WV = nn.ParameterList([nrm(d, dh, std=d ** -0.5) for _ in range(n_layers)])
        self.WO = nn.ParameterList([nrm(dh, d, std=dh ** -0.5) for _ in range(n_layers)])
        self.U = nrm(2, d, std=d ** -0.5)  # unembedding rows for B and E; F = z_E - z_B

    def embed(self, toks):
        h = self.E[toks] + self.P[None, :toks.shape[1]]
        if self.shift:
            prev = torch.cat([torch.full_like(toks[:, :1], self.voc['V']), toks[:, :-1]], 1)
            h = h + self.Eprev[prev]
        return h

    def forward(self, toks, delta=None, trace=False, patch=None):
        """Margin F at the last position. delta: (d, d) added to the last layer's score form M (for the gain
        matrix G = dD/dM). trace: also return per-layer attention and head outputs, and the residual stream 'h' after
        each layer. patch: (idx, vec) replaces the residual stream after layer 1 at position idx[i] of prompt i by
        vec[i] (activation patching, pilot 2)."""
        h = self.embed(toks)
        L = toks.shape[1]
        mask = torch.ones(L, L, dtype=torch.bool, device=toks.device).tril()
        tr = []
        for l in range(self.n_layers):
            q, k, v = h @ self.WQ[l], h @ self.WK[l], h @ self.WV[l]
            s = q @ k.transpose(1, 2) / math.sqrt(self.dh)
            if delta is not None and l == self.n_layers - 1:
                s = s + h @ delta @ h.transpose(1, 2)
            a = torch.softmax(s.masked_fill(~mask, float('-inf')), -1)
            out = (a @ v) @ self.WO[l]
            h = h + out
            if patch is not None and l == 0:
                h = h.clone()
                h[torch.arange(len(h), device=h.device), patch[0]] = patch[1]
            if trace:
                tr.append(dict(attn=a, out=out, h=h))
        F = h[:, -1] @ (self.U[1] - self.U[0])
        return (F, tr) if trace else F


MODELS = dict(attn2=dict(n_layers=2), attn1=dict(n_layers=1), shift1=dict(n_layers=1, shift=True))


def build(name, seed, d=64, dh=32, device='cpu'):
    torch.manual_seed(seed)
    return AttnOnly(d=d, dh=dh, **MODELS[name]).double().to(device)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def loss_fn(model, batch):
    return 0.5 * ((model(batch['toks']) - batch['vm']) ** 2).mean()


# ------------------------------------------------------------------ readouts
def CD(F, bank, group=4):
    """C = E[X F]/2, D = E[Z F]/2 on a family bank, with standard errors over families (group=4) or, for pilot 2's
    exchangeable bank, over layouts (group=8: both query choices x four value assignments)."""
    X, Z = bank['vm'] + bank['vo'], bank['vm'] - bank['vo']
    c = (X * F).view(-1, group).mean(1) / 2
    d = (Z * F).view(-1, group).mean(1) / 2
    n = len(c)
    return dict(C=c.mean().item(), D=d.mean().item(), C_se=(c.std() / n ** 0.5).item(), D_se=(d.std() / n ** 0.5).item())


def readout(model, bank):
    with torch.no_grad():
        F = model(bank['toks'])
    r = CD(F, bank)
    r['probe_loss'] = (0.5 * (F - bank['vm']) ** 2).mean().item()
    return r


def gain(model, bank):
    """G = dD/dM for the matching head's score form at the current weights, and the growth-law quantities:
    g = sigma_1(G)/sqrt(d_h) (the gain per unit Euclidean norm of a rank-one W_Q, W_K pair), the top singular pair
    (p, q) of G, the factors u = ||W_Q^T p||, w = ||W_K^T q||, the top-mode contribution sigma_1 (W_Q^T p).(W_K^T q)/dh
    to D, and the tenfold-dilution-free forecast rate lambda = 4 s_D g = 2 g."""
    l = model.n_layers - 1
    delta = torch.zeros(model.d, model.d, dtype=torch.float64, device=bank['toks'].device, requires_grad=True)
    F = model(bank['toks'], delta=delta)
    D = ((bank['vm'] - bank['vo']) * F).mean() / 2
    G, = torch.autograd.grad(D, delta)
    Uu, S, Vv = torch.linalg.svd(G)
    p, q = Uu[:, 0], Vv[0]
    a, b = model.WQ[l].detach().T @ p, model.WK[l].detach().T @ q
    dh = model.dh
    # D_lin: first-order prediction of the current D from the bilinear form alone, <G, M>
    M = model.WQ[l].detach() @ model.WK[l].detach().T / math.sqrt(dh)
    g = S[0].item() / math.sqrt(dh)
    return dict(D_disc=D.item(), g=g, lam=2 * g, sigma=S[:4].tolist(), u=a.norm().item(), w=b.norm().item(),
                cos_uw=(a @ b / (a.norm() * b.norm())).item(), D_top=(S[0] * (a @ b) / math.sqrt(dh)).item(),
                D_lin=(G * M).sum().item(), G=G.detach(), p=p.detach(), q=q.detach())


def routing(model, bank, gen):
    """Causal predecessor-routing test on layer 1 (attn2 only). At the matching value position j = p_m + 1, resample
    the token at j-1 (another key) or at one random earlier filler position, and compare the change in layer 1's head
    output at j. rho = mean ||delta_prev|| / (mean ||delta_prev|| + mean ||delta_other||): 0.5 for position-blind
    attention over two equally weighted tokens, -> 1 for a predecessor head. Also the mean attention weight j -> j-1."""
    toks, pm = bank['toks'][::4], bank['pm'][::4]  # one prompt per family
    NK = model.voc['keys'][1]
    f0, f1 = model.voc['fillers']
    j = pm + 1
    keep = pm >= 1  # needs at least one earlier position that is not the key
    toks, pm, j = toks[keep], pm[keep], j[keep]
    ar = torch.arange(len(toks), device=toks.device)
    t_prev = toks.clone()
    t_prev[ar, pm] = (toks[ar, pm] + torch.randint(1, NK, (len(toks),), generator=gen, device=toks.device)) % NK
    # an earlier position that holds a filler: choose uniformly among positions < pm holding fillers
    isf = (toks >= f0) & (toks < f1) & (torch.arange(toks.shape[1], device=toks.device)[None] < pm[:, None])
    has = isf.any(1)
    pick = torch.where(isf, torch.rand(isf.shape, generator=gen, device=toks.device), torch.full(isf.shape, -1.0, device=toks.device)).argmax(1)
    t_oth = toks.clone()
    t_oth[ar, pick] = f0 + (toks[ar, pick] - f0 + torch.randint(1, f1 - f0, (len(toks),), generator=gen, device=toks.device)) % (f1 - f0)
    with torch.no_grad():
        outs = [model(t, trace=True)[1][0] for t in (toks, t_prev, t_oth)]
    o = [x['out'][ar, j] for x in outs]
    dp = (o[1] - o[0]).norm(dim=1)[has].mean().item()
    do = (o[2] - o[0]).norm(dim=1)[has].mean().item()
    att = outs[0]['attn'][ar, j, pm].mean().item()
    return dict(rho=dp / (dp + do), d_prev=dp, d_other=do, attn_prev=att)


def scale_matching(model, p, q, f):
    """Multiply the top-mode coordinates of the matching head's W_Q (along p) and W_K (along q) by f, in place:
    W_Q <- W_Q - (1 - f) p p^T W_Q, W_K <- W_K - (1 - f) q q^T W_K. With f = 1/sqrt(10) the top-mode contribution
    sigma_1 (W_Q^T p).(W_K^T q)/sqrt(d_h) to D drops tenfold. Returns the Euclidean norm of the parameter change."""
    l = model.n_layers - 1
    with torch.no_grad():
        dQ = -(1 - f) * torch.outer(p, p @ model.WQ[l])
        dK = -(1 - f) * torch.outer(q, q @ model.WK[l])
        model.WQ[l] += dQ
        model.WK[l] += dK
    return math.sqrt(dQ.norm() ** 2 + dK.norm() ** 2)
