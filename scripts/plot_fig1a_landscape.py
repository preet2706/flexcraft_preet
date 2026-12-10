"""Figure 1a: schematic 3D fitness/energy landscape with valleys.

What the figure answers: why ProteinMPNN initialisation of a salad blueprint biases where
hallucination ends up. Random initialisation starts anywhere on the landscape and descends into
many different valleys; ProteinMPNN-of-blueprint initialisation starts on the slope of one
valley (the blueprint's fold) and so ends in that valley.

The landscape is analytic (three Gaussian wells of different depth, side by side along x, on a
gently curved, rippled base), so it is a schematic, not data. It is viewed from the side at a
low elevation so each valley's full profile is visible, and the surface is semi-transparent
(--alpha) so paths behind a valley wall stay visible. Well 0 (right, medium depth) is the
blueprint's fold; change TARGET/WELLS to move it. This script draws the bare landscape for further design in
Illustrator/Inkscape; `--trajectories True` additionally draws example gradient-descent paths
(random starts in the house grey, the ProteinMPNN start in the design orange) as a reference for where things go.

Outputs, in --out_path (default runs/manuscript_plots/fig1a_landscape/):

    landscape_3d.{pdf,svg,png}            the bare 3D surface
    landscape_3d_trajectories.{pdf,svg,png}   same view plus example descent paths
    landscape_topdown.{pdf,svg,png}       filled contour map (2D), handy for placing arrows
    landscape_points.json                 well centres, start points, path end points in
                                          landscape (x, y, z) coordinates

In the PDF/SVG the surface is rasterised (one image) and everything else stays vector, so the
file opens quickly in a vector editor; pass --vector_surface True for an all-vector mesh.

Run from the repo root with the `flexcraft_new` env:

    python scripts/plot_fig1a_landscape.py
    python scripts/plot_fig1a_landscape.py --elev 10 --azim -85 --alpha 0.4

Colours come from the manuscript palette in scripts/plot_manuscript_main_figure_v3.py: the
surface uses its sequential blue ramp (reversed, valleys darkest), random runs INK2, the
ProteinMPNN runs DESIGN_COLOR (orange). --cmap takes any matplotlib name to override.

The 3D outputs are cropped to the drawn content (via a draft render's alpha channel).
"""

import io
import os
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from matplotlib.transforms import Bbox
from matplotlib.colors import LinearSegmentedColormap

# --- house palette (copied from scripts/plot_manuscript_main_figure_v3.py; keep in sync) ---------
PALETTE = ["#2d69ae", "#91add9", "#f1a039", "#8fbc43", "#c53f77",
           "#52a4a5", "#d55650", "#65247d", "#469cdd", "#7ec3ea"]
BLUEPRINT_COLOR = PALETTE[0]
DESIGN_COLOR = PALETTE[2]
INK2 = "#52514e"


def tint(hex_colour, amount):
    """Blend a colour towards white; amount = share of the colour kept (0..1)."""
    rgb = np.array(matplotlib.colors.to_rgb(hex_colour))
    return matplotlib.colors.to_hex(1.0 - amount * (1.0 - rgb))


def shade(hex_colour, amount):
    """Blend a colour towards black; amount = share of the colour kept (0..1)."""
    return matplotlib.colors.to_hex(amount * np.array(matplotlib.colors.to_rgb(hex_colour)))


# the figure's sequential ramp ("palette_seq" in v3), low end first: valleys dark, ridges pale
LANDSCAPE_CMAP = LinearSegmentedColormap.from_list(
    "palette_seq_r", [shade(PALETTE[0], 0.6), PALETTE[0], tint(PALETTE[0], 0.55),
                      tint(PALETTE[0], 0.10)])
RANDOM_COLOR = INK2          # random-init runs
MPNN_COLOR = DESIGN_COLOR    # ProteinMPNN-of-blueprint runs


def get_cmap(name):
    return LANDSCAPE_CMAP if name == "palette" else plt.get_cmap(name)

# --- the landscape -----------------------------------------------------------------------------
# Each well: (x, y, depth, width). The wells sit side by side along x so that a side view
# (looking along y) shows every valley's full profile without one hiding another.
WELLS = [
    (1.75, 0.15, 0.85, 0.60),   # 0  target valley (blueprint fold), medium depth
    (-0.05, -0.15, 1.15, 0.65),  # 1  deepest
    (-1.85, 0.20, 0.65, 0.50),  # 2  shallowest
]
TARGET = 0
EXTENT_X = 3.2   # landscape spans [-EXTENT_X, EXTENT_X] x [-EXTENT_Y, EXTENT_Y]
EXTENT_Y = 1.8


def energy(x, y):
    """Height of the landscape. Lower = fitter."""
    z = 0.035 * x ** 2 + 0.08 * y ** 2                              # rim rises at the edges
    z += 0.05 * np.sin(1.9 * x + 0.4) * np.cos(1.7 * y - 0.3)      # small ruggedness
    for cx, cy, depth, width in WELLS:
        z -= depth * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * width ** 2))
    return z


def grad(x, y, h=1e-4):
    gx = (energy(x + h, y) - energy(x - h, y)) / (2 * h)
    gy = (energy(x, y + h) - energy(x, y - h)) / (2 * h)
    return gx, gy


def descend(x0, y0, lr=0.04, steps=300, noise=0.0, rng=None):
    """Noisy gradient descent; returns the path as an (n, 3) array."""
    p = np.array([x0, y0], dtype=float)
    path = [p.copy()]
    for i in range(steps):
        g = np.array(grad(*p))
        p = p - lr * g
        if noise and rng is not None:   # annealed: wander early, settle cleanly late
            p = p + rng.normal(0, noise * max(0.0, 1 - i / (0.5 * steps)) ** 2, 2)
        p = np.clip(p, [-EXTENT_X, -EXTENT_Y], [EXTENT_X, EXTENT_Y])
        path.append(p.copy())
    path = np.array(path)
    return np.column_stack([path, energy(path[:, 0], path[:, 1])])


def nearest_well(x, y):
    d = [(x - cx) ** 2 + (y - cy) ** 2 for cx, cy, _, _ in WELLS]
    return int(np.argmin(d))


# --- drawing -----------------------------------------------------------------------------------
def make_axes(args):
    fig = plt.figure(figsize=(args.width, args.height))
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    ax.view_init(elev=args.elev, azim=args.azim)
    ax.set_axis_off()
    ax.set_box_aspect((1, EXTENT_Y / EXTENT_X, args.z_aspect), zoom=1.0)
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def draw_surface(ax, X, Y, Z, args):
    cmap = get_cmap(args.cmap)
    ls = LightSource(azdeg=315, altdeg=45)
    rgb = ls.shade(Z, cmap=cmap, vert_exag=0.6, blend_mode="soft")
    rgb[..., 3] = args.alpha   # see-through, so paths behind a valley wall stay visible
    surf = ax.plot_surface(X, Y, Z, facecolors=rgb, rstride=1, cstride=1,
                           linewidth=0, antialiased=False, shade=False, zorder=1)
    if args.vector_surface != "True":
        surf.set_rasterized(True)
    if args.wireframe == "True":
        # grid lines drawn as part of a coarse transparent surface so they are depth-sorted
        # with it (a separate plot_wireframe would show through the front rim)
        step = max(1, X.shape[1] // 28)
        mesh = ax.plot_surface(X[::step, ::step], Y[::step, ::step], Z[::step, ::step] + 0.004,
                               color=(0, 0, 0, 0), edgecolor=(0, 0, 0, 0.18 * min(1.0, args.alpha + 0.3)),
                               linewidth=0.3, shade=False, zorder=2)
        if args.vector_surface != "True":
            mesh.set_rasterized(True)
    ax.set_xlim(-EXTENT_X, EXTENT_X)
    ax.set_ylim(-EXTENT_Y, EXTENT_Y)
    ax.set_zlim(Z.min(), Z.max())


def save(fig, out_path, name, dpi, ax=None):
    """Save as PDF/SVG/PNG. For 3D axes, crop to the drawn content: matplotlib's tight bbox is
    the whole (square) axes box, which leaves wide margins around a flat landscape."""
    bbox = "tight"
    if ax is not None:
        # draft render to memory, then crop to the pixels that are not transparent
        buf = io.BytesIO()
        draft_dpi = 100
        fig.savefig(buf, format="png", dpi=draft_dpi, transparent=True)
        buf.seek(0)
        alpha = plt.imread(buf)[..., 3]
        rows = np.where(alpha.max(1) > 0.01)[0]
        cols = np.where(alpha.max(0) > 0.01)[0]
        h = alpha.shape[0]
        bbox = Bbox([[cols[0] / draft_dpi, (h - rows[-1] - 1) / draft_dpi],
                     [(cols[-1] + 1) / draft_dpi, (h - rows[0]) / draft_dpi]]).padded(0.03)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(out_path, f"{name}.{ext}"), dpi=dpi,
                    transparent=True, bbox_inches=bbox, pad_inches=0.02)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out_path", default="runs/manuscript_plots/fig1a_landscape/")
    parser.add_argument("--resolution", type=int, default=112)
    parser.add_argument("--elev", type=float, default=16.0)
    parser.add_argument("--azim", type=float, default=-78.0)
    parser.add_argument("--z_aspect", type=float, default=0.35)
    parser.add_argument("--cmap", default="palette",
                        help="'palette' = the house blue ramp, or any matplotlib colormap name")
    parser.add_argument("--alpha", type=float, default=0.55,
                        help="surface opacity; 1 = opaque")
    parser.add_argument("--width", type=float, default=7.0)
    parser.add_argument("--height", type=float, default=7.0)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--wireframe", default="True")
    parser.add_argument("--vector_surface", default="False")
    parser.add_argument("--trajectories", default="True",
                        help="also write the reference version with descent paths")
    parser.add_argument("--num_random", type=int, default=7)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()
    os.makedirs(args.out_path, exist_ok=True)

    gx = np.linspace(-EXTENT_X, EXTENT_X, args.resolution)
    gy = np.linspace(-EXTENT_Y, EXTENT_Y, int(args.resolution * EXTENT_Y / EXTENT_X))
    X, Y = np.meshgrid(gx, gy)
    Z = energy(X, Y)

    # bare landscape
    fig, ax = make_axes(args)
    draw_surface(ax, X, Y, Z, args)
    save(fig, args.out_path, "landscape_3d", args.dpi, ax)

    # example trajectories: random starts spread over the landscape vs a ProteinMPNN start
    # placed on the slope of the target valley
    rng = np.random.default_rng(args.seed)
    random_paths = []
    # starts spread evenly across x (jittered) so every valley gets visited
    xs = np.linspace(-0.85, 0.85, args.num_random) * EXTENT_X
    for x0 in xs:
        x0 = x0 + rng.uniform(-0.2, 0.2)
        y0 = rng.uniform(-0.7, 0.7) * EXTENT_Y
        random_paths.append(descend(x0, y0, noise=0.035, rng=rng))
    tx, ty, _, tw = WELLS[TARGET]
    mpnn_start = (tx + 1.1 * tw, ty - 0.6 * tw)
    mpnn_paths = [descend(*mpnn_start, noise=0.025, rng=rng) for _ in range(3)]

    points = {
        "note": "landscape coordinates; z = energy(x, y), lower is fitter",
        "wells": [{"index": i, "x": cx, "y": cy, "z": float(energy(cx, cy)),
                   "target": i == TARGET} for i, (cx, cy, _, _) in enumerate(WELLS)],
        "random_runs": [{"start": p[0].tolist(), "end": p[-1].tolist(),
                         "end_well": nearest_well(*p[-1, :2])} for p in random_paths],
        "mpnn_runs": [{"start": p[0].tolist(), "end": p[-1].tolist(),
                       "end_well": nearest_well(*p[-1, :2])} for p in mpnn_paths],
    }
    with open(os.path.join(args.out_path, "landscape_points.json"), "w") as f:
        json.dump(points, f, indent=2)

    if args.trajectories == "True":
        lift = 0.02 * (Z.max() - Z.min())   # keep lines from sinking into the surface
        fig, ax = make_axes(args)
        draw_surface(ax, X, Y, Z, args)
        for p in random_paths:
            ax.plot(p[:, 0], p[:, 1], p[:, 2] + lift, color=RANDOM_COLOR, lw=1.0, zorder=5)
            ax.scatter(*p[0, :2], p[0, 2] + lift, s=14, color="white",
                       edgecolor=RANDOM_COLOR, linewidth=0.8, zorder=6)
            ax.scatter(*p[-1, :2], p[-1, 2] + lift, s=10, color=RANDOM_COLOR, zorder=6)
        for p in mpnn_paths:
            ax.plot(p[:, 0], p[:, 1], p[:, 2] + lift, color=MPNN_COLOR, lw=1.6, zorder=7)
        ax.scatter(*mpnn_start, energy(*mpnn_start) + lift, s=30, color=MPNN_COLOR,
                   edgecolor="white", linewidth=0.8, zorder=8)
        save(fig, args.out_path, "landscape_3d_trajectories", args.dpi, ax)

    # top-down contour map
    fig, ax = plt.subplots(figsize=(args.height, args.height))
    ax.contourf(X, Y, Z, levels=30, cmap=get_cmap(args.cmap))
    ax.contour(X, Y, Z, levels=30, colors=INK2, linewidths=0.25, alpha=0.4,
               linestyles="solid")
    for i, (cx, cy, _, _) in enumerate(WELLS):
        ax.annotate(str(i), (cx, cy), ha="center", va="center", fontsize=7,
                    color="white", fontweight="bold" if i == TARGET else "normal")
    ax.set_aspect("equal")
    ax.set_axis_off()
    save(fig, args.out_path, "landscape_topdown", args.dpi)

    ends = [r["end_well"] for r in points["random_runs"]]
    print(f"wrote {args.out_path}")
    print(f"random runs ended in wells {sorted(set(ends))} ({len(set(ends))} distinct)")
    print(f"mpnn runs ended in wells {[r['end_well'] for r in points['mpnn_runs']]}"
          f" (target = {TARGET})")


if __name__ == "__main__":
    main()
