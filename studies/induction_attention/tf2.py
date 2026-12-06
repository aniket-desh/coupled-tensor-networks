"""Pilot 2 readouts for the two-source task of tf.py: the exchangeable evaluation bank, token-type-matched predecessor
routing, activation patching of layer 1 at the value position, and the per-parameter-group decomposition of the
growth of D. Pilot 1's readouts (tf.CD with families of 4, tf.routing) are unchanged.

Notation as in tf.py: F is the margin at the last position, X = v_m + v_o, Z = v_m - v_o, C = E[X F]/2, D = E[Z F]/2,
half-MSE L = e_C^2 + e_D^2 + R with e = (0.5, 0.5) - (C, D) and R = (1/2) E[r^2] for the part r of F orthogonal to X
and Z. "Layer 1" is the first attention layer (index 0 in the code), the "final layer" the last (the matching head).
"""
import torch

from . import tf


# ------------------------------------------------------------------ exchangeable evaluation bank
def exch_bank(n, gen, device='cpu', task=tf.TASK):
    """n layouts x 8 prompts. A layout is two placed sources (positions p_a, p_b and keys k_a != k_b, placed as in
    pilot 1) and the fillers. Its 8 prompts are the two query choices (query = k_a, then query = k_b) times the four
    value assignments (v_m, v_o) in (+,+), (+,-), (-,+), (-,-). Since the unordered placement is that of tf.sample
    and the bank holds both role assignments with equal weight, the bank is a stratified sample of
    tf.sample(exch=True). Any F that does not depend on which key the query equals (a key-blind positional copier) is
    the same function of (p_a, v_a, p_b, v_b) under both query choices, and since Z flips sign when the roles swap,
    its D vanishes exactly within each layout.
    Order: prompt 8i + 4c + f is layout i, query choice c (0: a matches, 1: b matches), value assignment f, so
    tf.CD(F, bank, group=8) averages over layouts and families of 4 still share everything except the values."""
    L = task['L']
    voc = tf.vocab(task)
    b = tf.sample(n, gen, device=device, task=task)
    pa, pb, toks = b['pm'], b['po'], b['toks']
    rep = lambda x: x.repeat_interleave(8, 0)
    toks, pa, pb = rep(toks), rep(pa), rep(pb)
    c = torch.tensor([0] * 4 + [1] * 4, device=device).repeat(n)
    pm, po = torch.where(c == 0, pa, pb), torch.where(c == 0, pb, pa)
    vm = torch.tensor([1, 1, -1, -1], device=device).repeat(2 * n)
    vo = torch.tensor([1, -1, 1, -1], device=device).repeat(2 * n)
    ar = torch.arange(8 * n, device=device)
    toks[:, L - 1] = toks[ar, pm]
    toks[ar, pm + 1] = torch.where(vm > 0, voc['E'], voc['B'])
    toks[ar, po + 1] = torch.where(vo > 0, voc['E'], voc['B'])
    return dict(toks=toks, vm=vm.double(), vo=vo.double(), pm=pm, po=po, qchoice=c)


def other_key(toks, p1, p2, gen, NK):
    """A key token different from the keys at positions p1 and p2 (uniform over the NK - 2 others), one per row."""
    ar = torch.arange(len(toks), device=toks.device)
    lo = torch.minimum(toks[ar, p1], toks[ar, p2])
    hi = torch.maximum(toks[ar, p1], toks[ar, p2])
    r = torch.randint(0, NK - 2, (len(toks),), generator=gen, device=toks.device)
    r = r + (r >= lo)
    return r + (r >= hi)


def readout8(model, bank):
    with torch.no_grad():
        F = model(bank['toks'])
    r = tf.CD(F, bank, group=8)
    r['probe_loss'] = (0.5 * (F - bank['vm']) ** 2).mean().item()
    return r


# ------------------------------------------------------------------ routing with token-type-matched perturbations
def routing_tm(model, bank, gen):
    """Predecessor routing in layer 1, measured with perturbations of the same token type, on all four value
    assignments of every layout. In each layout take the later source: its value position j has a key at j - 1 (the
    predecessor), and the earlier source's key sits at least two positions before j - 1 (the comparison). Replace
    either key by the same third key r (different from both source keys) and measure the change in layer 1's head
    output at j. rho_tm = mean|delta_prev| / (mean|delta_prev| + mean|delta_cmp|): 0.5 if layer 1 treats the two
    key positions alike, 1 for a pure predecessor head. Layer 1 at j <= L - 2 cannot see the query, so the query
    choice is irrelevant and only the first four prompts of each layout are used.
    Also: mean layer-1 attention from j to the predecessor and to the comparison key, and the mean attention from
    every value position (both sources, all 8 prompts) to its predecessor."""
    NK = model.voc['keys'][1]
    sel = bank['qchoice'] == 0
    toks, pm, po = bank['toks'][sel], bank['pm'][sel], bank['po'][sel]
    late, early = torch.maximum(pm, po), torch.minimum(pm, po)
    j = late + 1
    ar = torch.arange(len(toks), device=toks.device)
    r = other_key(toks[::4], pm[::4], po[::4], gen, NK).repeat_interleave(4)  # one r per layout
    t_prev, t_cmp = toks.clone(), toks.clone()
    t_prev[ar, late] = r
    t_cmp[ar, early] = r
    with torch.no_grad():
        tr = [model(t, trace=True)[1][0] for t in (toks, t_prev, t_cmp)]
        _, trall = model(bank['toks'], trace=True)
    o = [x['out'][ar, j] for x in tr]
    dp = (o[1] - o[0]).norm(dim=1).mean().item()
    dc = (o[2] - o[0]).norm(dim=1).mean().item()
    A = trall[0]['attn']
    arb = torch.arange(len(A), device=A.device)
    a_pred = 0.5 * (A[arb, bank['pm'] + 1, bank['pm']] + A[arb, bank['po'] + 1, bank['po']]).mean().item()
    return dict(rho_tm=dp / (dp + dc), d_prev_tm=dp, d_cmp_tm=dc, attn_j_prev=tr[0]['attn'][ar, j, late].mean().item(),
                attn_j_cmp=tr[0]['attn'][ar, j, early].mean().item(), attn_val_pred=a_pred)


# ------------------------------------------------------------------ activation patching
def patch_D(model, bank, gen):
    """Causal effect of predecessor information on D through layer 1's representation at a value position. For every
    prompt replace the key before the matching value (at p_m) by a third key r, run the model, take the residual
    stream after layer 1 at the value position p_m + 1 from that run, and patch it into the clean run at the same
    position only. dD_m = D(clean) - D(patched): the part of D that needs layer 1 at the matching value position to
    carry its predecessor's identity. dD_o does the same for the other source (key at p_o, value position p_o + 1).
    r is the same for all 8 prompts of a layout. Returns D, C of the clean run and the changes."""
    NK = model.voc['keys'][1]
    toks, pm, po = bank['toks'], bank['pm'], bank['po']
    ar = torch.arange(len(toks), device=toks.device)
    r = other_key(toks[::8], pm[::8], po[::8], gen, NK).repeat_interleave(8)
    out = {}
    with torch.no_grad():
        clean = tf.CD(model(toks), bank, group=8)
        out.update(D_clean=clean['D'], C_clean=clean['C'])
        for name, p in (('m', pm), ('o', po)):
            tc = toks.clone()
            tc[ar, p] = r
            h1 = model(tc, trace=True)[1][0]['h'][ar, p + 1]
            pt = tf.CD(model(toks, patch=(p + 1, h1)), bank, group=8)
            out[f'dD_patch_{name}'] = clean['D'] - pt['D']
            out[f'dC_patch_{name}'] = clean['C'] - pt['C']
            out[f'dD_patch_{name}_se'] = pt['D_se']
    return out


# ------------------------------------------------------------------ growth of D by parameter group
def param_group(name, n_layers):
    """Parameter name -> fine group. Coarse groups (the brief's four): layer1 = L1_qk + L1_vo (attn2 only),
    final_qk, final_vo, emb_readout = tok_emb + pos_emb + prev_emb (shift1 only) + readout. The positional embedding
    P is counted in emb_readout."""
    if name in ('E',):
        return 'tok_emb'
    if name == 'P':
        return 'pos_emb'
    if name == 'Eprev':
        return 'prev_emb'
    if name == 'U':
        return 'readout'
    kind, l = name.split('.')
    tag = 'final' if int(l) == n_layers - 1 else 'L1'
    return f"{tag}_{'qk' if kind in ('WQ', 'WK') else 'vo'}"


COARSE = dict(layer1=('L1_qk', 'L1_vo'), final_qk=('final_qk',), final_vo=('final_vo',),
              emb_readout=('tok_emb', 'pos_emb', 'prev_emb', 'readout'))


def growth(model, bank, etas=()):
    """Gradient-flow decomposition of dD/dt on one fixed bank used for both D and L. Under dtheta/dt = -grad L,
    dD/dt = sum_b -<grad_b D, grad_b L>. With grad L = -2 e_C grad C - 2 e_D grad D + grad R (exact on the bank, see
    the module docstring), each group's term splits into self = 2 e_D |grad_b D|^2, cross = 2 e_C <grad_b D,
    grad_b C> and resid = -<grad_b D, grad_b R>.
    etas: validation steps. For each eta, theta' = theta - eta grad L (one full-gradient step on the bank) and the
    measured (D(theta') - D(theta))/eta is returned next to the predicted sum (agreement to O(eta))."""
    names, params = zip(*model.named_parameters())
    toks = bank['toks']
    X, Z = bank['vm'] + bank['vo'], bank['vm'] - bank['vo']
    F = model(toks)
    L = 0.5 * ((F - bank['vm']) ** 2).mean()
    C, D = (X * F).mean() / 2, (Z * F).mean() / 2
    gL = torch.autograd.grad(L, params, retain_graph=True)
    gC = torch.autograd.grad(C, params, retain_graph=True)
    gD = torch.autograd.grad(D, params)
    eC, eD = 0.5 - C.item(), 0.5 - D.item()
    fine = {}
    for n, a, b, c in zip(names, gD, gL, gC):
        gr = b + 2 * eC * c + 2 * eD * a  # grad R
        k = param_group(n, model.n_layers)
        f = fine.setdefault(k, dict(total=0.0, self=0.0, cross=0.0, resid=0.0, gD2=0.0, gL2=0.0))
        f['total'] += -(a * b).sum().item()
        f['self'] += 2 * eD * (a * a).sum().item()
        f['cross'] += 2 * eC * (a * c).sum().item()
        f['resid'] += -(a * gr).sum().item()
        f['gD2'] += (a * a).sum().item()
        f['gL2'] += (b * b).sum().item()
    coarse = {k: {q: sum(fine[g][q] for g in gs if g in fine) for q in ('total', 'self', 'cross', 'resid')}
              for k, gs in COARSE.items()}
    out = dict(D=D.item(), C=C.item(), L=L.item(), eC=eC, eD=eD, dDdt=sum(f['total'] for f in fine.values()),
               fine=fine, coarse=coarse)
    if etas:
        val = []
        with torch.no_grad():
            saved = [p.detach().clone() for p in params]
            for eta in etas:
                for p, g in zip(params, gL):
                    p -= eta * g
                D1 = ((Z * model(toks)).mean() / 2).item()
                val.append(dict(eta=eta, measured=(D1 - out['D']) / eta, predicted=out['dDdt']))
                for p, s in zip(params, saved):
                    p.copy_(s)
        out['validation'] = val
    return out
