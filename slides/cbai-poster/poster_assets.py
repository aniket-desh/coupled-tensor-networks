"""Data and logo assets for the CBAI poster (poster.tex). Run from the repository root:

    python slides/cbai-poster/poster_assets.py

Writes
  figures/attn_onsets_steps.dat  attention-model induction onsets in SGD steps, sorted by the ordinary onset.
  figures/logos/cbai-mark.png  the CBAI box mark, cut out of cbai.ai's 1707 px "logo, gray background" image and
                            recoloured with the blue-to-teal gradient of the poster kit's header logo.

The RHM row of the summary table (2.4x, 9/9 pairs) is quoted from studies/rhm/child_feature_enabling/README.md.
The other plots read the talk's data files in ../learning-dynamics/figures directly (coupling_*.dat, ind_toy_*.dat,
ind_attn_onsets.dat); their provenance is in the comments of ../learning-dynamics/slides.tex and induction_data.py.
The Illinois Block I and the Iliad wordmark are drawn in poster.tex from their SVG paths (figures/logos/*.svg).
"""
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
LOGO_SRC = HERE / "figures" / "logos" / "cbai-logo-gray-background.webp"   # cbai.ai, downloaded 2026-12-13


def attn_onsets():
    """Attention-model onsets in SGD steps (training time t = lr x steps, lr = 0.1), sorted by the ordinary onset."""
    d = np.loadtxt(ROOT / "slides/learning-dynamics/figures/ind_attn_onsets.dat")   # seed, ordinary, sub, sham (t)
    d = d[np.argsort(d[:, 1])]
    steps = d[:, 1:] / 0.1
    out = HERE / "figures" / "attn_onsets_steps.dat"
    np.savetxt(out, np.c_[np.arange(len(d)), d[:, 0], steps], fmt=["%d", "%d", "%.0f", "%.0f", "%.0f"],
               header="row seed ordinary copy_removed sham: SGD steps to induction onset (D >= 0.05), "
                      "from ../learning-dynamics/figures/ind_attn_onsets.dat (t / lr, lr = 0.1)")
    delay = steps[:, 1] - steps[:, 0]
    sham = np.abs(steps[:, 2] - steps[:, 0])
    print(f"attention: delay median {np.median(delay):.0f} steps ({delay.min():.0f}-{delay.max():.0f}, "
          f"{(delay > 0).sum()}/{len(delay)} positive), sham |delay| max {sham.max():.0f}")


def cbai_mark():
    """Alpha from darkness (ink #031A26 on grey #E9EAEC), then a left-to-right blue -> teal fill."""
    im = np.asarray(Image.open(LOGO_SRC).convert("L"), dtype=float)
    alpha = np.clip((233.0 - im) / (233.0 - 3.0), 0, 1)
    ys, xs = np.nonzero(alpha > 0.02)
    alpha = alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = alpha.shape
    blue, teal = np.array([0x35, 0x77, 0xFC]), np.array([0x11, 0xE8, 0xC3])
    t = np.linspace(0, 1, w)[None, :, None]
    rgb = (1 - t) * blue + t * teal
    rgba = np.concatenate([np.broadcast_to(rgb, (h, w, 3)), 255 * alpha[..., None]], axis=2)
    Image.fromarray(rgba.round().astype(np.uint8), "RGBA").save(HERE / "figures" / "logos" / "cbai-mark.png")
    print(f"CBAI mark: {w} x {h} px")


if __name__ == "__main__":
    attn_onsets()
    cbai_mark()
