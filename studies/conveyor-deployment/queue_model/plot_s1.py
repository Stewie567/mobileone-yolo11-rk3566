"""Draw Supplementary Fig. S1 from the board logs and familiar validation times."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from PIL import Image

from recompute import ROOT, REPEATS, coverage, finite, replays, uniform, validation

INK, MUTED, RANGE = "#172B3E", "#405361", "#B8CBD8"
RUST, GREEN, RULE = "#AE4515", "#00695E", "#E0E7EB"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 8, "text.color": INK,
    "axes.labelcolor": INK, "axes.labelsize": 8, "axes.edgecolor": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.1,
    "axes.axisbelow": True, "grid.color": RULE, "grid.linewidth": 1.1,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 1.1, "ytick.major.width": 1.1,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "path.simplify": False,
    "svg.fonttype": "none", "svg.hashsalt": "timely-frame-coverage",
    "pdf.fonttype": 42, "ps.fonttype": 42, "figure.facecolor": "white",
    "savefig.facecolor": "white", "savefig.transparent": False,
    "axes.facecolor": "white", "savefig.bbox": None,
}
MEAN = dict(color=INK, lw=2.1, solid_capstyle="butt")
FINITE = dict(color=RUST, lw=1.35, ls=(0, (4, 3)))
UNIFORM = dict(color=GREEN, lw=1.7, ls=(0, (0.85, 2.1)), dash_capstyle="round")
PANELS = [
    ("B", "H6 bound", 30, "latest", (35, 110), range(40, 111, 10), (50, 100)),
    ("D", "H6 default", 20, "latest", (70, 150), range(70, 151, 10), (100,)),
    ("M", "MobileOne-MMSE", 30, "latest", (50, 95), range(50, 96, 5), (71,)),
    ("D", "H6 default", 10, "fifo", (82, 87), range(82, 88), (84,)),
]


def panel(ax, i, spec, service, data):
    key, name, hz, policy, limits, ticks, marks = spec
    S, T, n = service[key], 1000 / hz, 12 * hz
    runs = data["familiar", key, hz, 12, policy]
    observed = [runs[r]["R"] for r in REPEATS]
    _, predicted = finite(S, T, n, policy)
    # Evaluate both steps on the union of all jumps, including ties.
    x = np.unique(np.concatenate([*observed, predicted, limits, marks]))
    x = x[(x >= limits[0]) & (x <= limits[1])]
    y = np.array([coverage(sample, n, x) for sample in observed])
    ax.fill_between(x, y.min(0), y.max(0), step="post", facecolor=RANGE, linewidth=0)
    ax.step(x, y.mean(0), where="post", **MEAN)
    ax.step(x, coverage(predicted, n, x), where="post", **FINITE)
    if policy == "latest":
        knots = np.sort([*limits, S, S + T])
        ax.plot(knots, uniform(S, T, knots), **UNIFORM)
    for d in marks:
        ax.axvline(d, lw=1.1, color="#82929F", ls=(0, (2, 3)), zorder=1.6)
        measured = np.mean([coverage(sample, n, d) for sample in observed])
        ax.scatter(d, measured, s=25, color=INK, zorder=5, edgecolor="white", linewidth=1.1)
    if i >= 2:
        estimate = (f"Uniform {uniform(S, T, d):.1f}%" if i == 2 else
                    f"Finite {coverage(predicted, n, d):.0f}%")
        xpos, ypos = (0.035, 0.89) if i == 2 else (0.586, 0.44)
        ax.text(xpos, ypos, f"At {d} ms", va="top", weight="bold", transform=ax.transAxes)
        ax.text(xpos, ypos - 0.12, f"Observed {measured:.1f}%\n{estimate}",
                va="top", transform=ax.transAxes, linespacing=1.35,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.3))
    ax.set(xlim=limits, xticks=list(ticks), ylim=(-4, 105), yticks=[0, 25, 50, 75, 100],
           xlabel="Deadline (ms)")
    if not i % 2:
        ax.set_ylabel("Timely frames (%)")
    ax.grid(axis="y")
    ax.text(-0.155, 1.078, "abcd"[i], weight="bold", transform=ax.transAxes)
    policy_label = "Latest" if policy == "latest" else "FIFO"
    ax.text(0, 1.078, f"{name}  ·  {hz}/s  ·  {policy_label}", weight="bold",
            transform=ax.transAxes)


def draw():
    S = {k: times.mean(axis=1).mean() for k, times in validation().items()}
    measurements = replays("familiar")
    fig, axes = plt.subplots(2, 2, figsize=(168 / 25.4, 122 / 25.4), dpi=144)
    fig.subplots_adjust(top=0.846, left=0.104, bottom=0.112, right=0.969,
                        wspace=0.265, hspace=0.60)
    for i, (ax, spec) in enumerate(zip(axes.flat, PANELS)):
        panel(ax, i, spec, S, measurements)
    handles = [Line2D([], [], **MEAN), Patch(facecolor=RANGE),
               Line2D([], [], **FINITE), Line2D([], [], **UNIFORM)]
    fig.legend(handles, ["Observed mean", "Run range", "Finite model", "Uniform phase"],
               ncol=4, loc="upper center", bbox_to_anchor=(0.52, 0.995), frameon=False,
               columnspacing=1.55, handlelength=2.55, handletextpad=0.58)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preview", action="store_true", help="Only render the 180 dpi PNG")
    target = parser.parse_args()
    out = target.out.resolve()
    if out.is_relative_to(ROOT):
        parser.error("Choose a folder outside this package")
    out.mkdir(parents=True, exist_ok=True)
    stem = out / "Supplementary_Fig_S1"
    with mpl.rc_context(STYLE):
        fig = draw()
        fig.savefig(stem.with_suffix(".png"), dpi=180 if target.preview else 300)
        if not target.preview:
            fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None})
            fig.savefig(stem.with_suffix(".svg"), metadata={"Date": None})
            fig.savefig(stem.with_suffix(".eps"))
            fig.set_dpi(600)
            fig.canvas.draw()
            image = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba())
            image.convert("RGB").save(stem.with_suffix(".tif"), dpi=(600, 600), compression="tiff_lzw")
        plt.close(fig)


if __name__ == "__main__":
    main()
