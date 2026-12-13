"""2D PCA of word2vec embeddings for a few semantic groups, for the "Word2Vec is a deep linear network" slide.

Reads a w2v_run.npz written by word2vec_text8.py (it holds the vocabulary and the final embeddings W). Each chosen
word's embedding is normalized to unit length (cosine geometry, the one the analogy test uses), and PCA is fit on
the chosen words only, so the two axes are the directions that best spread these groups apart. A PCA of the whole
vocabulary would spend its top components on other structure (word frequency, names, topics).

Usage:  python w2v_pca.py RUN.npz [--preview out.png] [--tex figures/w2v_pca.tex]
The .tex file defines \\wordvecpca as a list of x/y/group/word entries, scaled so the cloud fits in [-1, 1]^2,
and \\wordvecpca<group> as each group's centre.
"""
import argparse
from pathlib import Path

import numpy as np

GROUPS = {
    "numbers": "one two three four five six seven eight nine ten".split(),
    # "may" is left out: it is also the modal verb, and in these embeddings it sits away from the other months
    "months": "january february march april june july august september october november december".split(),
    "countries": "france germany italy spain china japan russia india egypt greece".split(),
    "family": "man woman king queen father mother son daughter brother sister".split(),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--preview", default=None)
    ap.add_argument("--tex", default=None)
    a = ap.parse_args()
    d = np.load(a.run)
    vocab, W = list(d["vocab"]), d["W"].astype(np.float64)
    index = {w: k for k, w in enumerate(vocab)}
    rows = [(g, w) for g, ws in GROUPS.items() for w in ws if w in index]
    missing = [w for ws in GROUPS.values() for w in ws if w not in index]
    print(f"{len(rows)} words, missing from the vocabulary: {missing}")
    X = np.stack([W[index[w]] for _, w in rows])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    X -= X.mean(0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    Z = X @ Vt[:2].T
    print(f"variance explained by PC1, PC2: {S[0]**2/np.sum(S**2):.2f}, {S[1]**2/np.sum(S**2):.2f}")
    Z /= np.abs(Z).max(0)                            # each axis to [-1, 1]

    if a.preview:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for g in GROUPS:
            k = [i for i, (gg, _) in enumerate(rows) if gg == g]
            ax.scatter(Z[k, 0], Z[k, 1], label=g)
            for i in k:
                ax.annotate(rows[i][1], Z[i], fontsize=7)
        ax.legend(); fig.savefig(a.preview, dpi=110)
    if a.tex:
        with open(a.tex, "w") as f:
            f.write(f"% from w2v_pca.py on {Path(a.run).name}: PCA of unit-normalized embeddings of the listed words\n")
            f.write("\\def\\wordvecpca{" + ",".join(f"{x:.3f}/{y:.3f}/{g}/{w}" for (g, w), (x, y) in zip(rows, Z))
                    + "}\n")
            for g in GROUPS:                                 # group centres, for placing the slide's labels
                k = [i for i, (gg, _) in enumerate(rows) if gg == g]
                f.write(f"\\def\\wordvecpca{g}{{{Z[k, 0].mean():.3f},{Z[k, 1].mean():.3f}}}\n")
