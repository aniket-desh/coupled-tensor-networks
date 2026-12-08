"""word2vec as a two-layer (tied) linear network, trained on text8, for the "Word2Vec is a deep linear network" slide.

Model (Karkada et al. 2025, arXiv 2502.09863, Theorem 1, constant-G setting with Psi+ = Psi- = (P_ij + P_i P_j)^-1):
the quartic surrogate of skip-gram with negative sampling is, up to a constant, the unweighted factorization

    L(W) = 1/4 || W W^T - M* ||_F^2,     M*_ij = 2 (P_ij - P_i P_j) / (P_ij + P_i P_j),

with one embedding matrix W (V x d, row i is word i's embedding). In network form f(e_i) = W_u W_e e_i with
W_e = W^T and W_u = W: a two-layer linear network with tied weights whose target is M*. Gradient descent on L
from small init learns the positive eigendirections of M* one at a time (largest first), so the loss falls in steps.

P_ij is the symmetric co-occurrence distribution of word pairs at distance 1..window (unweighted) among the V most
frequent words of text8 (pairs touching other words are dropped, positions are kept); P_i is its marginal.

Step size and length. Mode k (eigenvalue lam_k of M*) switches on near t ~ log(lam_k / u0) / (2 lam_k), u0 ~ sigma^2,
with width ~ 1/lam_k, so a smaller init spreads the steps apart relative to their width. --lr auto takes
0.05 / lam_1 (gradient descent is stable for lr * 2 lam_1 < 2); --steps auto runs to 1.5 times the switch-on time of
mode d, so every learnable mode has converged.

Usage:
    python word2vec_text8.py TEXT8 [--vocab 5000 --dim 100 --window 5 --sigma 1e-12 --lr 5e-5 --steps 5000]
                             [--analogies questions-words.txt] [--device cuda] [--out figures]
The defaults reproduce the CPU run behind the slide (V = 5000, d = 100). Writes, into --out:
    w2v_run.npz       parameters, seed, eigenvalues of M*, loss curve, analogy readouts over training,
                      the vocabulary and the final embeddings W (float16)
    w2v_analogy.tex   2D coordinates of man, woman, king, queen for the slide (\\wordvecman etc.)
    w2v_window.tex    the real text8 window around "king" shown on the slide
plot_w2v_loss.py turns w2v_run.npz into the slide's w2v_loss.dat.
"""
import argparse
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

WORDS = ["man", "woman", "king", "queen", "prince", "princess", "he", "she", "boy", "girl"]


def cooccurrence(path, V, window):
    toks = Path(path).read_text().split()
    vocab = [w for w, _ in Counter(toks).most_common(V)]
    index = {w: k for k, w in enumerate(vocab)}
    ids = np.array([index.get(w, -1) for w in toks], dtype=np.int64)
    C = np.zeros(V * V, dtype=np.float64)
    for o in range(1, window + 1):
        a, b = ids[:-o], ids[o:]
        keep = (a >= 0) & (b >= 0)
        C += np.bincount(a[keep] * V + b[keep], minlength=V * V)
    C = C.reshape(V, V)
    C = C + C.T                                       # both orders: P_ij symmetric
    return toks, vocab, C


def target(C):
    P = C / C.sum()
    p = P.sum(1)                                      # marginal = unigram over kept pairs
    Q = np.outer(p, p)
    return 2 * (P - Q) / (P + Q)                      # in [-2, 2]; 0/0 cannot occur since p_i > 0


def load_analogies(path, index):
    """Google analogy questions a:b :: c:d with all four words in the vocabulary, as an (n, 4) index array."""
    q = []
    for line in Path(path).read_text().splitlines():
        w = line.lower().split()
        if len(w) == 4 and not line.startswith(":") and all(x in index for x in w):
            q.append([index[x] for x in w])
    return torch.tensor(q, dtype=torch.long)


@torch.no_grad()
def analogy_readout(W, Q, iking, iman, iwoman, iqueen):
    """Accuracy on the questions Q (d = nearest word to b - a + c by cosine, excluding a, b, c) and the rank of
    'queen' for king - man + woman (1 = nearest)."""
    E = W / W.norm(dim=1, keepdim=True).clamp_min(1e-30)
    acc = float("nan")
    if Q is not None and len(Q):
        hits = 0
        for chunk in Q.split(2048):
            s = (E[chunk[:, 1]] - E[chunk[:, 0]] + E[chunk[:, 2]]) @ E.T
            s.scatter_(1, chunk[:, :3], -float("inf"))
            hits += int((s.argmax(1) == chunk[:, 3]).sum())
        acc = hits / len(Q)
    s = E @ (W[iking] - W[iman] + W[iwoman])
    s[[iking, iman, iwoman]] = -float("inf")
    rank = int((s > s[iqueen]).sum()) + 1
    return acc, rank


def train(M, a, Q, idx):
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    Mt = torch.tensor(M, dtype=torch.float32, device=dev)
    W = a.sigma * torch.randn(M.shape[0], a.dim, device=dev)
    rec = {"t": [], "loss": [], "t_an": [], "acc": [], "queen_rank": []}
    every = max(a.steps // 2000, 1)                   # about 2000 loss points per run
    every_an = max(a.steps // 200, 1)                 # about 200 analogy readouts per run
    for s in range(a.steps + 1):
        R = Mt - W @ W.T                              # residual
        if s % every == 0:
            rec["t"].append(s * a.lr); rec["loss"].append(0.25 * float((R * R).sum()))
        if s % every_an == 0:
            acc, rank = analogy_readout(W, Q, *idx)
            rec["t_an"].append(s * a.lr); rec["acc"].append(acc); rec["queen_rank"].append(rank)
        W += a.lr * (R @ W)                           # -dL/dW = (M* - W W^T) W
    return W.cpu().numpy(), {k: np.array(v) for k, v in rec.items()}


def plane(W, index):
    e = {w: W[index[w]] for w in WORDS if w in index}
    g1, g2 = e["woman"] - e["man"], e["queen"] - e["king"]
    cos = float(g1 @ g2 / np.linalg.norm(g1) / np.linalg.norm(g2))
    # 2D frame: x = mean gender offset, y = mean royalty offset orthogonalized against it
    gx = (g1 + g2) / 2; gx /= np.linalg.norm(gx)
    ry = (e["king"] - e["man"] + e["queen"] - e["woman"]) / 2
    ry -= (ry @ gx) * gx; ry /= np.linalg.norm(ry)
    c = (e["man"] + e["woman"] + e["king"] + e["queen"]) / 4
    xy = {w: ((e[w] - c) @ gx, (e[w] - c) @ ry) for w in ("man", "woman", "king", "queen")}
    return cos, xy, e


def nearest(W, index, vocab, k=5):
    E = W / np.linalg.norm(W, axis=1, keepdims=True)
    q = W[index["king"]] - W[index["man"]] + W[index["woman"]]
    s = E @ (q / np.linalg.norm(q))
    s[[index["king"], index["man"], index["woman"]]] = -np.inf
    return [vocab[j] for j in np.argsort(-s)[:k]]


def king_window(toks):
    """The +-2 window around 'king' in the first text8 occurrence of 'the king of england'."""
    k = next(k for k in range(2, len(toks) - 3) if toks[k - 1:k + 3] == ["the", "king", "of", "england"])
    return toks[k - 2:k + 3]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text8")
    ap.add_argument("--vocab", type=int, default=5000)
    ap.add_argument("--dim", type=int, default=100)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--sigma", type=float, default=1e-12)
    ap.add_argument("--lr", default="5e-5", help="a number, or 'auto' for 0.05 / lam_1")
    ap.add_argument("--steps", default="5000", help="a number, or 'auto' to run to 1.5x mode d's switch-on time")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--analogies", default=None, help="Google analogy file (questions-words.txt), optional")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(Path(__file__).parent / "figures"))
    a = ap.parse_args()

    t0 = time.time()
    toks, vocab, C = cooccurrence(a.text8, a.vocab, a.window)
    M = target(C)
    lam = torch.linalg.eigvalsh(torch.tensor(M, dtype=torch.float32, device=a.device)).flip(0).cpu().numpy()
    print(f"cooc+eig {time.time()-t0:.0f}s  top eigenvalues of M*: {np.round(lam[:8], 1)}  "
          f"lam_d {lam[a.dim-1]:.1f}  #positive {int((lam > 0).sum())}", flush=True)
    a.lr = 0.05 / lam[0] if a.lr == "auto" else float(a.lr)
    if a.steps == "auto":
        u0 = a.sigma ** 2 * a.vocab                   # init scale of one mode's end-to-end strength
        a.steps = math.ceil(1.5 * math.log(lam[a.dim - 1] / u0) / (2 * lam[a.dim - 1]) / a.lr)
    a.steps = int(a.steps)
    print(f"lr {a.lr:.3g}  steps {a.steps}", flush=True)

    index = {w: k for k, w in enumerate(vocab)}
    Q = load_analogies(a.analogies, index).to(a.device) if a.analogies else None
    idx = (index["king"], index["man"], index["woman"], index["queen"])
    W, rec = train(M, a, Q, idx)
    floor = 0.25 * (np.sum(lam ** 2) - np.sum(np.clip(lam[:a.dim], 0, None) ** 2))
    print(f"train {time.time()-t0:.0f}s  loss {rec['loss'][0]:.1f} -> {rec['loss'][-1]:.1f}  "
          f"(floor for rank {a.dim}: {floor:.1f})", flush=True)
    cos, xy, e = plane(W, index)
    top = nearest(W, index, vocab)
    print("king - man + woman ->", top, f"  cos(woman-man, queen-king) = {cos:.2f}  "
          f"analogy accuracy {rec['acc'][-1]:.3f} on {0 if Q is None else len(Q)} questions", flush=True)
    win = king_window(toks)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "w2v_run.npz", V=a.vocab, WINDOW=a.window, D=a.dim, SIGMA=a.sigma, LR=a.lr, STEPS=a.steps,
             SEED=a.seed, eig=lam[:max(500, a.dim)], loss_floor=floor, n_questions=0 if Q is None else len(Q),
             words=list(e), emb=np.stack(list(e.values())), analogy_top=top, analogy_cos=cos,
             vocab=np.array(vocab), W=W.astype(np.float16), **rec)   # full embeddings, for w2v_pca.py
    with open(out / "w2v_analogy.tex", "w") as f:
        f.write(f"% from word2vec_text8.py (V={a.vocab}, d={a.dim}): man/woman/king/queen in the (gender, royalty) "
                f"plane; cos = {cos:.2f}\n")
        for w, (x, y) in xy.items():
            f.write(f"\\def\\wordvec{w}{{{x:.4f},{y:.4f}}}\n")
    with open(out / "w2v_window.tex", "w") as f:
        f.write("\\def\\wordvecwindow{" + ",".join(win) + "}\n")
