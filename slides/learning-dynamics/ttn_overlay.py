"""Radial tree-tensor-network lattice as a transparent overlay, CBAI colours (#3577fc -> #11e8c3).

A binary TTN with 2^DEPTH physical legs, drawn radially: the root tensor sits at the centre, level-d tensors on
a ring of radius d, bonds stippled as rows of dots along spiral arcs, and each leaf tensor has one physical leg
pointing outward. Outputs (all transparent background):
  ttn_radial.{pdf,png}            the whole tree, square, to place and crop yourself
  ttn_corner_overlay.{pdf,png}    16:9, tree centred just off the top-left corner so a quarter of it splays in
  ttn_preview_{light,dark}.png    the corner overlay on CBAI light/dark backgrounds with placeholder title text
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from pathlib import Path

# title font of the research-slide Beamer template (TeX Gyre Pagella Bold)
TITLE_FONT = FontProperties(fname="/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-bold.otf")

OUT = Path(__file__).parent / "figures"
CM = LinearSegmentedColormap.from_list("cbai", ["#3577fc", "#11e8c3"])
DEPTH, LEG, SPACING = 7, 0.75, 0.045          # levels, physical-leg length, dot spacing (radius units)
rng = np.random.default_rng(0)


def tree():
    """Return per-level (radius, angle) arrays; level DEPTH has 2^DEPTH leaves evenly spaced in angle."""
    n = 2 ** DEPTH
    ang = [2 * np.pi * (np.arange(n) + 0.5) / n]
    for _ in range(DEPTH):                    # parent angle = mean of its two (adjacent) children
        ang.append(ang[-1].reshape(-1, 2).mean(1))
    ang = ang[::-1]                           # ang[d] has 2^d entries, d = 0 is the root
    return [(float(d), a) for d, a in enumerate(ang)]


def stipple(r0, a0, r1, a1):
    """Dots along the arc that interpolates radius and angle linearly from (r0,a0) to (r1,a1)."""
    s = np.linspace(0, 1, 400)
    r = r0 + (r1 - r0) * s; a = a0 + (a1 - a0) * s
    x, y = r * np.cos(a), r * np.sin(a)
    L = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    k = max(int(L[-1] / SPACING), 2)
    t = np.interp(np.linspace(0, L[-1], k + 1)[1:-1], L, s)
    rr = r0 + (r1 - r0) * t; aa = a0 + (a1 - a0) * t
    return rr * np.cos(aa), rr * np.sin(aa), rr


def draw(ax, center=(0, 0), scale=1.0, rot=0.0, size=1.0):
    lv = tree(); R = DEPTH + LEG
    xs, ys, rs, ss = [], [], [], []
    def add(x, y, r, s):
        xs.append(x); ys.append(y); rs.append(r); ss.append(s)
    for d in range(DEPTH):                    # bonds between level d and d+1
        r0, A0 = lv[d]; r1, A1 = lv[d + 1]
        for i, a1 in enumerate(A1):
            x, y, r = stipple(r0, A0[i // 2], r1, a1)
            add(x, y, r, np.full_like(x, 2.2))
    rD, AD = lv[-1]
    for a in AD:                              # physical legs
        x, y, r = stipple(rD, a, rD + LEG, a)
        add(x, y, r, np.full_like(x, 1.6))
        add(np.array([(rD + LEG) * np.cos(a)]), np.array([(rD + LEG) * np.sin(a)]), np.array([rD + LEG]), np.array([5.0]))
    for d, (r, A) in enumerate(lv):           # tensors: larger dots, shrinking with depth
        add(r * np.cos(A), r * np.sin(A), np.full(len(A), r), np.full(len(A), 70 * 0.72 ** d + 8))
    x, y, r, s = map(np.concatenate, (xs, ys, rs, ss))
    s = s * np.exp(0.15 * rng.standard_normal(len(s)))          # slight size jitter, point-cloud feel
    c, sn = np.cos(rot), np.sin(rot)
    X = center[0] + scale * (c * x - sn * y); Y = center[1] + scale * (sn * x + c * y)
    ax.scatter(X, Y, s=s * size, c=CM(r / R), lw=0, alpha=0.95)
    return R


# whole tree, square
fig = plt.figure(figsize=(8, 8)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
R = draw(ax); ax.set_xlim(-R * 1.03, R * 1.03); ax.set_ylim(-R * 1.03, R * 1.03); ax.set_aspect("equal")
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"ttn_radial.{ext}", transparent=True, dpi=300)
plt.close(fig)


# 16:9 corner overlay: slide coordinates x in [0,16], y in [0,9]; tree centred just off the top-left corner
def corner(ax):
    draw(ax, center=(-0.7, 9.7), scale=6.3 / R, rot=0.13, size=1.7)
    ax.set_xlim(0, 16); ax.set_ylim(0, 9)

fig = plt.figure(figsize=(16, 9)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); corner(ax)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"ttn_corner_overlay.{ext}", transparent=True, dpi=200)
plt.close(fig)

# previews with placeholder text (Helvetica-like sans, centred, as on a plain title slide)
for name, bg, fg in (("light", "#ffffff", "#000000"), ("dark", "#031a26", "#f5f5f5")):
    fig = plt.figure(figsize=(16, 9), facecolor=bg); ax = fig.add_axes([0, 0, 1, 1], facecolor=bg)
    ax.set_axis_off(); corner(ax)
    ax.text(8, 4.85, "Toy models of learning dynamics", ha="center", va="center", fontsize=54, color=fg, fontproperties=TITLE_FONT)
    ax.text(8, 3.85, "from deep linear networks to fully connected networks", ha="center", va="center", fontsize=24, color=fg)
    fig.savefig(OUT / f"ttn_preview_{name}.png", facecolor=bg, dpi=120)
    plt.close(fig)
print("done")
