"""Title-slide background art in the CBAI palette (cbai.ai site CSS: accent gradient #3577fc -> #11e8c3,
'black' hsl(198,86%,8%) = #031a26, dark accent #1c2435, light background #f5f5f5).

  A  gradient flow of the scalar two-layer linear net L = (1 - a b)^2 / 2: streamlines, the minima hyperbola
     ab = 1, and small-init trajectories that leave the saddle at the origin along a = b
  B  two-layer linear net mode learning u(t) = s / (1 + (s/u0 - 1) e^{-2 s t}) for many init scales u0,
     against log t: stacked sigmoids and the summed staircase
  D  spectrum: the linear-net flow field (left) dissolving into the neuron trajectories of a two-layer ReLU
     net trained from small init on a 4-neuron teacher (right), drawn at (angle, log-norm)
Each is rendered on the dark background and on the light one.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from pathlib import Path

OUT = Path(__file__).parent / "figures"
BLUE, TEAL = "#3577fc", "#11e8c3"
THEMES = {
    "dark":  dict(bg="#031a26", lo="#1c3a5c", hi_line="#e9fbff", glow=TEAL, dot="#e9fbff"),
    "light": dict(bg="#f5f5f5", lo="#c9d6ea", hi_line="#031a26", glow=BLUE, dot="#031a26"),
}
W, H = 16, 9


def cmap_for(th):
    # background-ish blue -> CBAI blue -> CBAI teal
    return LinearSegmentedColormap.from_list("cbai", [th["lo"], BLUE, TEAL])


def canvas(th):
    fig = plt.figure(figsize=(W, H), facecolor=th["bg"])
    ax = fig.add_axes([0, 0, 1, 1], facecolor=th["bg"])
    ax.set_axis_off()
    return fig, ax


def glow(ax, segs, color, lw, alpha, layers=((7, 0.05), (3.5, 0.12), (1, 1.0)), z=3):
    for mult, a in layers:
        ax.add_collection(LineCollection(segs, colors=color, linewidths=lw * mult,
                                         alpha=alpha * a, capstyle="round", zorder=z))


def fade(ax, th, xlim, ylim, side="right", start=0.45, end=0.75, z=4):
    """Overlay a horizontal ramp of the background colour (alpha 0 -> 1) to dissolve one side."""
    x = np.linspace(0, 1, 800)
    alpha = np.clip((x - start) / (end - start), 0, 1)
    alpha = alpha * alpha * (3 - 2 * alpha)          # smoothstep
    if side == "left":
        alpha = alpha[::-1]
    rgba = np.tile(np.array(to_rgba(th["bg"])), (1, len(x), 1)); rgba[0, :, 3] = alpha
    ax.imshow(rgba, extent=[*xlim, *ylim], aspect="auto", zorder=z, interpolation="bilinear")


def save(fig, name, th_name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}_{th_name}.{ext}", facecolor=fig.get_facecolor(), dpi=200)
    plt.close(fig)


# ---------- A: scalar deep linear net, gradient flow ----------
def draw_flow(ax, th, xlim, ylim, density=2.4):
    a, b = np.meshgrid(np.linspace(*xlim, 700), np.linspace(*ylim, 400))
    r = 1 - a * b                                    # residual
    da, db = r * b, r * a                            # -grad L
    speed = np.hypot(da, db)
    sp = ax.streamplot(a, b, da, db, density=density, color=np.log1p(speed), cmap=cmap_for(th),
                       linewidth=0.5 + 0.9 * np.tanh(speed / 3), arrowsize=0.45, zorder=1)
    sp.lines.set_alpha(0.6)
    sp.arrows.set_alpha(0.6)
    for sgn in (1, -1):                              # minima manifold ab = 1
        x = sgn * np.linspace(1 / ylim[1], max(abs(xlim[0]), abs(xlim[1])), 500)
        glow(ax, [np.stack([x, 1 / x], 1)], th["glow"], 1.8, 1.0)
    for c in np.linspace(-0.9, 0.9, 7):              # small-init trajectories (conserve a^2 - b^2)
        z = np.array([1e-2 + c * 0.05, 1e-2 - c * 0.05]); traj = [z.copy()]
        for _ in range(4000):
            z += 0.01 * (1 - z[0] * z[1]) * z[::-1]; traj.append(z.copy())
        t = np.array(traj)
        for s in (1, -1):
            glow(ax, [s * t], th["hi_line"], 1.0, 0.85)
    ax.set_xlim(xlim); ax.set_ylim(ylim)


# ---------- B: Saxe mode sigmoids ----------
def draw_modes(ax, th):
    s = np.array([3.0, 1.6, 0.9, 0.5, 0.28])         # teacher singular values
    logt = np.linspace(-2.2, 3.4, 1500); t = 10 ** logt
    cm = cmap_for(th)
    u0s = np.geomspace(1e-6, 3e-1, 60)               # init scale: small -> large
    for k, u0 in enumerate(u0s):
        col = cm(0.2 + 0.8 * k / (len(u0s) - 1))
        modes = s[:, None] / (1 + (s[:, None] / u0 - 1) * np.exp(-2 * s[:, None] * t))
        glow(ax, [np.stack([logt, modes.sum(0)], 1)], [col], 0.9, 0.6, layers=((5, 0.05), (1, 1.0)))
        for m in modes:
            ax.plot(logt, m, color=col, lw=0.35, alpha=0.28)
    ax.set_xlim(logt[0], logt[-1]); ax.set_ylim(-0.3, s.sum() * 1.12)


# ---------- C: two-layer ReLU net from small init ----------
def relu_trajectories(n_neurons=220, steps=12000, lr=0.08, init=1e-3, seed=3):
    rng = np.random.default_rng(seed)
    n = 3000
    X = rng.standard_normal((n, 2))
    angs = np.array([0.4, 2.0, 3.4, 4.9])
    y = np.maximum(X @ np.stack([np.cos(angs), np.sin(angs)], 0), 0) @ np.array([1.0, 0.8, 1.2, 0.9])
    w = init * rng.standard_normal((n_neurons, 2))
    a = np.abs(np.linalg.norm(w, axis=1))            # positive output weights so few neurons die
    record = set(np.unique(np.geomspace(1, steps, 700).astype(int)))   # log-spaced snapshots
    hist = []
    for i in range(1, steps + 1):
        pre = X @ w.T; h = np.maximum(pre, 0); r = h @ a - y
        ga = h.T @ r / n
        gw = ((r[:, None] * (pre > 0)) * a).T @ X / n
        a -= lr * ga; w -= lr * gw
        if i in record:
            hist.append(w.copy())
    return np.array(hist)                            # (T, N, 2)


def draw_relu(ax, th, hist, center, R, alpha=1.0):
    ang = np.unwrap(np.arctan2(hist[..., 1], hist[..., 0]), axis=0)
    rad = np.log10(np.linalg.norm(hist, axis=-1))    # log-norm radius: slow alignment phase stays visible
    rad = R * (rad - rad.min()) / (rad.max() - rad.min())
    xs = center[0] + rad * np.cos(ang); ys = center[1] + rad * np.sin(ang)
    T = xs.shape[0]; cm = cmap_for(th)
    cols = cm(np.linspace(0.1, 1.0, T - 1)); cols[:, 3] = alpha * np.linspace(0.15, 0.85, T - 1)
    for j in range(xs.shape[1]):
        pts = np.stack([xs[:, j], ys[:, j]], 1); segs = np.stack([pts[:-1], pts[1:]], 1)
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=0.7, zorder=5))
        ax.add_collection(LineCollection(segs[-T // 4:], colors=cols[-T // 4:], linewidths=3.5,
                                         alpha=0.05 * alpha, zorder=5))
    ax.scatter(xs[-1], ys[-1], s=5, color=th["dot"], alpha=0.75 * alpha, lw=0, zorder=6)


def alignment_trajectories(n=260, T=500, dt=0.02, seed=5):
    """Reduced early-alignment picture of a ReLU layer from small init: each neuron's direction theta
    rotates toward its nearest teacher direction (d theta/dt = -k sin(theta - theta*)) while its log-norm
    grows at rate lambda cos(theta - theta*), so norms stay tiny until a neuron is aligned and then take
    off along a few spokes, saturating at a per-neuron scale. Radius in draw_relu is log-norm."""
    rng = np.random.default_rng(seed)
    teach = np.array([0.4, 2.0, 3.4, 4.9])
    th = rng.uniform(0, 2 * np.pi, n); logr = np.log(1e-3) + 0.2 * rng.standard_normal(n)
    k = 1.4 * np.exp(0.35 * rng.standard_normal(n))             # per-neuron rotation rate
    jitter = 0.05 * rng.standard_normal(n)                      # spoke width
    cap = np.log(rng.uniform(0.25, 1.0, n))                     # per-neuron final norm
    out = []
    for _ in range(T):
        d = (th[:, None] - teach[None, :] - jitter[:, None] + np.pi) % (2 * np.pi) - np.pi
        j = np.abs(d).argmin(1); dj = d[np.arange(n), j]
        th = th - dt * k * np.sin(dj)
        logr = np.minimum(logr + dt * 1.6 * np.cos(dj), cap)
        out.append(np.stack([np.exp(logr) * np.cos(th), np.exp(logr) * np.sin(th)], -1))
    return np.array(out)


hist = alignment_trajectories()

for name, th in THEMES.items():
    fig, ax = canvas(th); draw_flow(ax, th, (-3.2, 3.2), (-1.8, 1.8)); save(fig, "A_dln_flow", name)
    fig, ax = canvas(th); draw_modes(ax, th); save(fig, "B_mode_staircases", name)
    fig, ax = canvas(th)
    xl, yl = (-5.12, 5.12), (-2.88, 2.88)
    draw_flow(ax, th, (xl[0] - 0.8, xl[1] - 0.8), yl, density=2.6)   # saddle sits left of centre
    ax.set_xlim(xl); ax.set_ylim(yl)
    fade(ax, th, xl, yl, side="right", start=0.42, end=0.7)
    draw_relu(ax, th, hist, center=(3.0, 0.0), R=2.2)
    ax.set_xlim(xl); ax.set_ylim(yl)
    save(fig, "D_spectrum", name)
print("done")
