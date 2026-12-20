"""Draw Figures 1–4 from the accompanying CSV files without network access."""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import NullLocator
import numpy as np
from PIL import Image

DATA = Path(__file__).resolve().parent
WIDTH = 168
SIZE, STROKE = 8, 1.05
INK, MUTED, RULE = "#172B3E", "#405361", "#E0E7EB"
BLUE, RUST, GREEN = "#174F83", "#AE4515", "#00695E"
HOST, API, NPU, REST = "#286697", "#D8892E", "#248273", "#B8C6D0"
TIMELY, LATE, REPLACED, UNMATCHED = "#155D91", "#E49C3F", "#694A7E", "#BECBD3"
HATCH = "///"
POLICIES = ["FIFO", "Latest"]
SYSTEMS = ["H6 default", "H6 bound", "MobileOne-MMSE", "YOLO11n-MMSE"]
ROUTES = ["UINT8 default", "FP32 cast", "FP16 cast", "FP16 scalar pass-through",
          "FP16 LUT pass-through", "FP16 LUT bound"]
STYLE = {
    "font.family": "DejaVu Sans", "font.size": SIZE, "text.color": INK, "hatch.linewidth": STROKE,
    "axes.labelcolor": INK, "axes.labelsize": SIZE, "axes.edgecolor": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": STROKE,
    "axes.axisbelow": True, "grid.color": RULE, "grid.linewidth": STROKE,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": STROKE, "ytick.major.width": STROKE,
    "xtick.labelsize": SIZE, "ytick.labelsize": SIZE, "lines.markeredgewidth": STROKE,
    "svg.fonttype": "none", "svg.hashsalt": "input-and-queue", "path.simplify": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "figure.facecolor": "white",
    "savefig.facecolor": "white", "savefig.transparent": False,
    "axes.facecolor": "white", "savefig.bbox": None,
}


def rows(file):
    with (DATA / (file + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def select(table, **filters):
    return [row for row in table if all(row[k] == str(v) for k, v in filters.items())]


def figure(height):
    fig = plt.figure(figsize=(WIDTH / 25.4, height / 25.4), dpi=144)
    fig.height_mm = height
    return fig


def axis(fig, x, y, w, h):
    """Position an axis in millimetres from the upper left of the page."""
    return fig.add_axes([x / WIDTH, 1 - (y + h) / fig.height_mm, w / WIDTH, h / fig.height_mm])


def point(fig, x, y):
    return x / WIDTH, 1 - y / fig.height_mm


def text(fig, x, y, words, ha="center", color=INK, bold=False, **kwargs):
    return fig.text(*point(fig, x, y), words, ha=ha, va="center", fontsize=SIZE, color=color,
                    fontweight="bold" if bold else "normal", **kwargs)


def letter(fig, x, y, char):
    text(fig, x, y, char, "left", bold=True)


def rule(fig, x, y, x2, color=RULE, width=STROKE):
    a, b = point(fig, x, y), point(fig, x2, y)
    fig.add_artist(Line2D([a[0], b[0]], [a[1], b[1]], lw=width, color=color,
                          solid_capstyle="butt", transform=fig.transFigure))


def arrow(fig, x, y, x2):
    fig.add_artist(FancyArrowPatch(point(fig, x, y), point(fig, x2, y), color=MUTED,
                                   arrowstyle="-|>", mutation_scale=8, lw=STROKE,
                                   shrinkA=0, shrinkB=0, transform=fig.transFigure))


def swatch(fig, x, y, color, label):
    fig.add_artist(Rectangle(point(fig, x, y + 1.25), 4.2 / WIDTH, 2.5 / fig.height_mm,
                             facecolor=color, edgecolor="white", linewidth=0,
                             hatch=HATCH if color == REPLACED else None, transform=fig.transFigure))
    text(fig, x + 5.6, y, label, "left")


def marker_key(fig, x, y, color, marker, label, filled=False):
    a, b = point(fig, x, y)
    fig.add_artist(Line2D([a], [b], marker=marker, ms=4.5, markeredgewidth=1.05,
                          markerfacecolor=color if filled else "white",
                          markeredgecolor=color, transform=fig.transFigure))
    text(fig, x + 3.2, y, label, "left")


def figure_1():
    table = rows("input_timing")
    stages = ["prepare_ms", "input_api_ms", "run_ms", "remaining_ms"]
    means, deviations = {}, {}
    for route in ROUTES:
        subset = select(table, route=route)
        assert len(subset) == 3 and {r["images"] for r in subset} == {"310"}
        means[route] = [mean(float(r[k]) for r in subset) for k in stages + ["total_ms"]]
        deviations[route] = stdev(float(r["total_ms"]) for r in subset)
        assert abs(sum(means[route][:4]) - means[route][-1]) < 1e-6

    fig = figure(97)
    letter(fig, 1, 4, "a")
    for x, left, right, heading, c in [
        (20, 8, 32, "H6 input", MUTED), (57, 36, 78, "Host preparation", HOST),
        (103, 82, 124, "Submit or sync", RUST), (147, 128, 166, "NPU call", GREEN)
    ]:
        text(fig, x, 4, heading, bold=True, color=c)
        rule(fig, left, 7.2, right, c)
    for y, route, name, preparation, api in [
        (13, ROUTES[0], "Default", "Retain UINT8 pixels", "Submit UINT8"),
        (25, ROUTES[-1], "Bound", "Write FP16 via LUT", "Sync bound buffer")
    ]:
        t = means[route]
        text(fig, 20, y, name, bold=True)
        text(fig, 57, y, f"{preparation}\n{t[0]:.2f} ms")
        text(fig, 103, y, f"{api}\n{t[1]:.2f} ms")
        text(fig, 147, y, f"Same H6 model\n{t[2]:.2f} ms")
        for start, end in [(29, 36), (76, 83), (122, 129)]:
            arrow(fig, start, y, end)
    rule(fig, 8, 19, 166)
    rule(fig, 8, 31, 166)
    letter(fig, 1, 37, "b")
    for x, c, label in [(11, HOST, "Host preparation"), (48, API, "Submit or sync"),
                        (84, NPU, "NPU call"), (108, REST, "Other stages")]:
        swatch(fig, x, 37, c, label)
    text(fig, 152, 37, "Total (ms)", bold=True)
    ax = axis(fig, 42, 41, 90, 42)
    ax.set(ylim=(5.5, -0.5), xlim=(0, 108))
    ax.set_xticks(range(0, 101, 20))
    ax.set_yticks(range(6), ROUTES)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.grid(axis="x")
    ax.set_xlabel("Processing time per image (ms)", labelpad=3)
    for i, route in enumerate(ROUTES):
        t = means[route]
        left = 0
        for value, color in zip(t[:4], [HOST, API, NPU, REST]):
            ax.barh(i, value, height=0.63, left=left, color=color, linewidth=0)
            left += value
        text(fig, 164.5, 44.5 + 7 * i, f"{t[-1]:.2f} ± {deviations[route]:.2f}", "right")
    return fig


def figure_2():
    replay = rows("replay")
    stats = []
    for impl in SYSTEMS:
        for rate in (10, 20, 30):
            for policy in POLICIES:
                run = select(replay, implementation=impl, rate_per_s=rate, policy=policy)
                service = {float(r["validation_service_ms"]) for r in run}
                assert len(service) == 1 and len(run) == 3
                rho = rate * service.pop() / 1000
                forecast = 100 * min(1, 1 / rho)
                observed = [100 * int(r["starts"]) / int(r["arrivals"]) for r in run]
                stats.append((rho, mean(observed), mean(observed) - forecast, stdev(observed)))

    fig = figure(87)
    letter(fig, 1, 10, "a")
    letter(fig, 81, 10, "b")
    rule(fig, 39, 4.5, 46, INK, 1.3)
    text(fig, 48, 4.5, "Capacity estimate", "left")
    marker_key(fig, 93, 4.5, BLUE, "o", "FIFO")
    marker_key(fig, 115, 4.5, RUST, "D", "Latest", True)
    a = axis(fig, 15, 13, 61, 59)
    b = axis(fig, 122, 13, 43, 59)
    a.set(xlim=(0.3, 2.66), ylim=(30, 106), yticks=[40, 60, 80, 100],
          xticks=[0.5, 1.0, 1.5, 2.0, 2.5])
    a.set_ylabel("Arrivals starting service in the window (%)", labelpad=3)
    a.set_xlabel("Validation load, ρ", labelpad=4)
    a.grid(axis="y")
    a.axvline(1, color=MUTED, ls=(0, (3, 2.5)), lw=STROKE)
    a.text(1.065, 36, "ρ = 1", color=MUTED)
    xs = np.r_[0.3, np.linspace(1, 2.66, 300)]
    a.plot(xs, 100 * np.minimum(1, 1 / xs), c=INK, lw=1.25, zorder=1)
    b.set(xlim=(-0.8, 0.8), ylim=(11.5, -0.5), xticks=[-0.6, -0.3, 0, 0.3, 0.6])
    b.set_yticks(range(12), [10, 20, 30] * 4)
    b.tick_params(axis="y", length=0, pad=4)
    b.axvline(0, color=MUTED, lw=STROKE)
    b.grid(axis="x")
    b.spines["left"].set_visible(False)
    text(fig, 116.5, 10, "Arrivals/s", bold=True)
    text(fig, 146, 10, "Observed − predicted", bold=True)
    text(fig, 142.5, 80.3, "Difference (percentage points)")
    for j, impl in enumerate(SYSTEMS):
        text(fig, 110, 13 + 59 * (j + 0.5) / 4, impl, "right")
        if j:
            rule(fig, 85, 13 + 59 * j / 4, 165)
    for i, (x, y, gap, sd) in enumerate(stats):
        fifo = i % 2 == 0
        marker, color = ("o", BLUE) if fifo else ("D", RUST)
        a.plot(x, y, marker=marker, color=color, ms=6.5 if fifo else 2.5,
               mec=color, mfc="white" if fifo else color, mew=1.05, zorder=3 if fifo else 4)
        b.errorbar(gap, i // 2 + (-0.175 if fifo else 0.175), xerr=sd if sd else None,
                   fmt=marker, color=color, ms=3.5 if fifo else 2.6, mfc="white" if fifo else color,
                   mew=STROKE, ecolor=color, elinewidth=STROKE, capsize=1.65)
    return fig


def figure_3():
    trace = rows("response")
    fig = figure(104)
    for col, rate in enumerate((20, 30)):
        x = 18 + col * 81
        letter(fig, x - 16, 4, "ab"[col])
        letter(fig, x - 16, 55, "cd"[col])
        text(fig, x + 32, 4, f"{rate} arrivals/s, " + ("FIFO" if not col else "bound input"), bold=True)
        left = ("H6 default", "FIFO") if col == 0 else ("H6 bound", "FIFO")
        right = ("H6 bound", "FIFO") if col == 0 else ("H6 bound", "Latest")
        first = (GREEN, "^", "Default") if not col else (BLUE, "o", "FIFO")
        second = (BLUE, "o", "Bound") if not col else (RUST, "D", "Latest")
        a, b = axis(fig, x, 9, 65, 35), axis(fig, x, 60, 65, 31)
        a.set_yscale("log")
        a.set(xlim=(-0.15, 12.15), ylim=(30, 12500), xticks=range(0, 13, 2))
        a.set_yticks([50, 100, 1000, 10000], ["50", "100", "1000", "10,000"])
        a.yaxis.set_minor_locator(NullLocator())
        b.set(xlim=(-9, 259), ylim=(32, 270) if not col else (32, 154),
              xticks=range(0, 251, 50), yticks=[50, 100, 150, 200, 250] if not col else [50, 75, 100, 125, 150])
        a.set_xlabel("Scheduled arrival (s)", labelpad=2.8)
        b.set_xlabel("Scheduled arrival (ms)", labelpad=2.8)
        for ax in (a, b):
            if not col:
                ax.set_ylabel("Response (ms)")
                ax.yaxis.set_label_coords(-0.197, 0.5)
            ax.axhline(100, lw=STROKE, ls=(0, (4, 2.5)), c=MUTED, zorder=1)
            ax.grid(axis="y")
        # Label each trace directly. The upper points use logarithmic response axes.
        for j, ((impl, policy), (color, mark, label)) in enumerate(((left, first), (right, second))):
            subset = select(trace, implementation=impl, rate_per_s=rate, policy=policy)
            assert len(subset) == 3 * rate * 12
            # Replaced arrivals have no response. Retain only completed frames here.
            xy = np.array([(float(r["scheduled_ms"]), float(r["response_ms"]))
                           for r in subset if r["response_ms"]])
            a.scatter(xy[:, 0] / 1000, xy[:, 1], c=color, marker=mark, s=2.9, linewidth=0)
            zoom = xy[xy[:, 0] <= 250]
            if mark == "o":
                # Open circles distinguish near-simultaneous early FIFO and Latest returns.
                b.scatter(zoom[:, 0], zoom[:, 1], edgecolors=color, facecolors="none",
                          marker=mark, s=29, linewidth=STROKE)
            else:
                b.scatter(zoom[:, 0], zoom[:, 1], c=color, marker=mark, s=23 if not col else 9,
                          linewidth=0)
            # Draw a short leader to an actual completed frame on the full trace.
            tx, ty = xy[np.argmin(np.abs(xy[:, 0] - 9400))]
            label_y = (2500 if not col else 1700) if not j else 205
            a.annotate(label, xy=(tx / 1000, ty), xytext=(tx / 1000, label_y),
                       ha="center", va="center", color=color, weight="bold",
                       arrowprops={"arrowstyle": "-", "color": color, "lw": STROKE,
                                   "shrinkA": 2.3, "shrinkB": 1})
            bx, by = (((55, 225), (202, 74)) if not col else ((55, 113), (207, 41)))[j]
            b.text(bx, by, label, color=color, ha="center", va="center", weight="bold")
    return fig


def figure_4():
    replay = rows("replay")
    fig = figure(86)
    letter(fig, 1, 4.5, "a")
    letter(fig, 106, 4.5, "b")
    text(fig, 76, 4.5, "Frame outcomes", bold=True)
    text(fig, 137, 4.5, "Annotation outcomes", bold=True)
    for x, color, label in [(9, TIMELY, "Within 100 ms"), (43, LATE, "After 100 ms"),
                            (75, REPLACED, "Replaced frames"), (113, UNMATCHED, "No reference match")]:
        swatch(fig, x, 12, color, label)
    for col, left in enumerate((46, 107)):
        ax = axis(fig, left, 21, 46, 51)
        ax.set(xlim=(0, 100), ylim=(7.5, -0.5), yticks=[], xticks=[0, 25, 50, 75, 100])
        ax.set_xlabel(("All arrivals (%)" if col == 0 else "All annotation appearances (%)"), labelpad=3)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
        text(fig, left + 53, 18, "Timely", bold=True)
        for i, syst in enumerate(SYSTEMS):
            if not col:
                text(fig, 29.5, 21 + (i + .5) * 51 / 4, syst, "right")
                if i:
                    rule(fig, 2, 21 + i * 51 / 4, 166)
            for j, policy in enumerate(POLICIES):
                idx = 2 * i + j
                y = 21 + (idx + 0.5) * 51 / 8
                if not col:
                    text(fig, 43.5, y, policy, "right")
                subset = select(replay, implementation=syst, rate_per_s=30, policy=policy)
                assert len(subset) == 3
                def total(field):
                    return sum(int(r[field]) for r in subset)
                if col == 0:
                    n, t, r = total("arrivals"), total("timely"), total("replaced")
                    segments = [t, n - t - r, r]
                else:
                    n = total("annotations")
                    segments = [total(q) for q in ("matches_timely", "matches_late", "matches_replaced_reference")]
                    segments.append(n - sum(segments))
                assert min(segments) >= 0 and n == (1080 if col == 0 else 2802)
                offset = 0
                for size, color in zip(segments, (TIMELY, LATE, REPLACED, UNMATCHED)):
                    # A zero-width hatch can produce a spurious edge in some PDF viewers.
                    if not size:
                        continue
                    ax.barh(idx, 100 * size / n, height=0.72, left=offset, color=color, linewidth=0,
                            edgecolor="white", hatch=HATCH if color == REPLACED else None)
                    offset += 100 * size / n
                text(fig, left + 59.0, y, f"{100 * segments[0] / n:.2f}%", "right", color=BLUE)
    return fig


def export(fig, number, target, preview):
    path = target / f"Fig_{number}"
    if preview:
        fig.savefig(path.with_suffix(".png"), dpi=180)
        return
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(path.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(path.with_suffix(".eps"))
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.set_dpi(600)
    fig.canvas.draw()
    image = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba())
    image.convert("RGB").save(path.with_suffix(".tif"), dpi=(600, 600), compression="tiff_lzw")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("figures"))
    parser.add_argument("--preview", action="store_true", help="Write only 180 dpi PNG previews")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context(STYLE):
        for number, builder in enumerate([figure_1, figure_2, figure_3, figure_4], start=1):
            fig = builder()
            export(fig, number, args.out, args.preview)
            plt.close(fig)


if __name__ == "__main__":
    main()
