"""The five figures of the paper."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex, to_rgb
from matplotlib.lines import Line2D
import numpy as np

from analysis import common, predictions, references, sizes, tumors
from redraw import planar

WIDTH = 522 / 72.27                 # inches of a full page width
LABEL, PANEL = 7, 9                 # font sizes in points
# One color per meaning in all figures.
SIZE_POSITION = "#008A72"           # a step that changes size and position
SHAPE = "#C24E0E"                   # a step that changes the shape
RAW, OTHER = "#586878", "#96A7B8"   # models as they are, context
INK, LIGHT, FILL = "#26313b", "#dfe4e9", "#e6eaee"
# From a model that draws small to one that draws large.
RAMP = LinearSegmentedColormap.from_list("model_size", ("#dcd8f2", "#b9b1e3", "#8a7ecb", "#5a4aa6", "#2b1d63"))
SIZE_NORM = Normalize(-.4, .4, clip=True)
ARCH = dict(deeplabv3_r50="DeepLabV3", fpn_convnext="FPN-ConvNeXt", nnunet_2d="nnU-Net style",
            segformer_b0="SegFormer", unet_r34="U-Net R34", unet_scratch="U-Net scratch")
SETTINGS = dict(refuge="REFUGE, new camera", refuge_source="REFUGE, training camera",
                chaksu_to_refuge="Chákṣu to REFUGE", refuge_to_chaksu="REFUGE to Chákṣu",
                chaksu="Chákṣu", riga="RIGA+")
SKIN = dict(T2_T1="Skin, semi-automatic/polygon", T2_T3="Skin, semi-automatic/automatic", T1_T3="Skin, polygon/automatic")
PUBLISHED = dict(ji2021_cup_dice=("Optic cup, Ji et al.", "o", 17, True), liao2023_cup_soft=("Optic cup, Liao et al.", "o", 14, False),
                 liao2023_disc_soft=("Optic disc, Liao et al.", "s", 11, False))
# Raters, models and their names in Fig. 1. The models of RIGA+ each learned from one of the two raters, who drew by hand.
EXAMPLES = dict(refuge=(("R1", "R7"), ("segformer_b0", "fpn_convnext"), ("SegFormer", "FPN")),
                riga_taught=(("R2", "R5"), ("R2/segformer_b0", "R5/segformer_b0"), ("R2's model", "R5's model")))


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "stixsans",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.borderaxespad": .3, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.2, "lines.markersize": 3.5, "figure.dpi": 150, "savefig.dpi": 600, "pdf.fonttype": 42,
        "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": .02, "figure.constrained_layout.w_pad": .02})


def ink(color):
    """A light color made dark enough for text on white."""
    r, g, b = to_rgb(color)
    luminance = .2126 * r + .7152 * g + .0722 * b
    return to_hex([c * min(1, .55 / luminance) for c in (r, g, b)])


def label_line_ends(ax, lines):
    """Name several lines at their ends, moved apart so that the names do not overlap. Set the range of the axis first."""
    ax.figure.canvas.draw()
    at = lambda line: ax.transData.transform((line.get_xdata()[-1], line.get_ydata()[-1]))[1] * 72 / ax.figure.dpi
    lines = sorted(lines, key=at)
    ends, placed = [at(line) for line in lines], []
    for y in ends:
        placed.append(max(y, placed[-1] + LABEL * 1.3) if placed else y)
    down = (sum(ends) - sum(placed)) / len(ends)
    for line, y, new in zip(lines, ends, placed):
        ax.annotate(line.get_label(), (line.get_xdata()[-1], line.get_ydata()[-1]), xytext=(4, new + down - y), textcoords="offset points",
                    va="center", ha="left", fontsize=LABEL, color=ink(line.get_color()))


def model_color(x):
    return RAMP(SIZE_NORM(x))


def size_axis(ax, ticks):
    ax.set_xticks(np.log(ticks), [f"{t:g}" for t in ticks])
    ax.minorticks_off()


def cup_masks(setting, case, raters, models):
    """The masks of some raters for one image and the first-seed masks of some models."""
    names, masks, runs, _ = common.load_setting(setting)
    first_seed = {model: path for model, seed, path in runs if seed == 0}
    drawn = []
    for model in models:
        with np.load(first_seed[model]) as z:
            drawn.append(z["logits"][case, 1] >= 0)
    return [common.unpack(masks[case, names.index(r), 1]) for r in raters], drawn


def example(setting, raters, models, shapes_differ=False):
    """The image whose four gaps lie closest to the means over all images, among those whose outlines all end inside the image.

    Cells run over the size and position of the first and second rater, and within each over the shape of both.
    With shapes_differ, only the half of the images counts whose two outlines agree less once size and position are the same.
    """
    data = references.load(setting, "cup")
    a, b = (list(data["raters"]).index(r) for r in raters)
    pairs = [tuple(p) for p in data["pairs"].tolist()]
    there, back = pairs.index((a, b)), pairs.index((b, a))
    sp = planar.METHODS.index("size_position")
    x = data["native"].astype(float), data["redrawn"][:, :, sp].astype(float)
    score = np.stack([x[0][:, :, a], x[1][:, :, back], x[1][:, :, there], x[0][:, :, b]], axis=-1)
    first, second = (score[:, data["models"] == m].mean(1) for m in models)
    gaps = 100 * (first - second)
    alike = data["agreement"][:, 1 + sp, there]
    for case in ((gaps - gaps.mean(0))**2).sum(1).argsort():
        (one, two), outlines = cup_masks(setting, case, raters, models)
        cells = [one, planar.redraw(two, one, "size_position"), planar.redraw(one, two, "size_position"), two]
        inside = not any(m[[0, -1]].any() or m[:, [0, -1]].any() for m in cells + outlines)
        if inside and not (shapes_differ and alike[case] > np.median(alike)):
            return cells, outlines, gaps.mean(0)


def draw_example(figure, cells, outlines, means, raters, models):
    """Two by two references in gray under the outlines of the two example models, with the leader over all images."""
    axes = figure.subplots(2, 2, gridspec_kw=dict(hspace=.04, wspace=.04))
    y, x = np.nonzero(np.logical_or.reduce(cells + outlines))
    cx, cy, half = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2, max(np.ptp(x), np.ptp(y)) / 2 * 1.1
    line = [model_color(np.log(1.55)), model_color(np.log(.95))]
    for k, (ax, cell) in enumerate(zip(axes.flat, cells)):
        ax.contourf(cell, [.5, 1.5], colors=[LIGHT])
        ax.contour(cell, [.5], colors=[OTHER], linewidths=.8)
        for mask, color in zip(outlines, line):
            ax.contour(mask, [.5], colors=[color], linewidths=1.0)
        ax.set(xlim=(cx - half, cx + half), ylim=(cy + half * 1.32, cy - half), xticks=[], yticks=[], aspect="equal")
        ax.spines[:].set_visible(False)
        winner = int(means[k] < 0)
        ax.text(.5, .0, f"{models[winner]} +{abs(means[k]):.1f}", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=6.5, color=ink(line[winner]), fontweight="bold").set_in_layout(False)
    for ax, name in zip(axes[0], raters):
        ax.set_title(f"Shape of\n{name}", color=SHAPE, fontsize=6.8, pad=2, linespacing=1.05)
    for ax, name in zip(axes[:, 0], raters):
        ax.set_ylabel(f"Size, position\nof {name}", color=SIZE_POSITION, fontsize=6.8, labelpad=1, linespacing=1.05)
    figure.supylabel(" ", fontsize=2)


def gap_steps(data, redrawn, prefix=""):
    """How the gap between two models changes from one rater to another, in full, with size and position, and with shape after that.

    ``redrawn`` holds the Dice against the first rater of every pair with the size and position of the second.
    """
    names = [m for m in np.unique(data["models"]) if m.startswith(prefix)]
    seeds = [np.flatnonzero(data["models"] == m) for m in names]
    average = lambda x: 100 * np.stack([x[:, k].astype(float).mean((0, 1)) for k in seeds])
    native, midway = average(data["native"]), average(redrawn)
    i, j = np.triu_indices(len(names), 1)
    a, b = data["pairs"].T
    gap = lambda x: x[i] - x[j]
    return tuple(np.ravel(x) for x in (gap(native[:, b] - native[:, a]), gap(midway - native[:, a]), gap(native[:, b] - midway)))


def two_steps(ax, rows, size):
    """Every change of a gap against the part that each of the two steps brings."""
    full, first, second = (np.concatenate(x) for x in zip(*rows))
    limit = 1.06 * max(np.abs(full).max(), np.abs(first).max())
    ax.plot([-limit, limit], [-limit, limit], color=OTHER, lw=.6, zorder=0)
    ax.axhline(0, color=OTHER, lw=.6, zorder=0)
    for part, color in ((first, SIZE_POSITION), (second, SHAPE)):
        ax.scatter(full, part, s=size, color=color, lw=0, alpha=.45 if len(full) > 500 else .8, rasterized=True, zorder=2)
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")


def figure1(d):
    fig = plt.figure(figsize=(WIDTH, 1.9))
    left, middle, right = fig.subfigures(1, 3, width_ratios=[1.72, 1.72, 3.8], wspace=.02)
    for sub, (setting, (raters, models, names)) in zip((left, middle), EXAMPLES.items()):
        cells, outlines, means = example(setting, raters, models, shapes_differ=sub is middle)
        draw_example(sub, cells, outlines, means, raters, names)

    panels = right.subplots(1, 3, gridspec_kw=dict(wspace=.02))
    in_plane = lambda data, prefix="": gap_steps(data, data["redrawn"][:, :, planar.METHODS.index("size_position")], prefix)
    eyes = [in_plane(references.load(s, t)) for s in SETTINGS for t in ("cup", "disc")]
    lesions = [in_plane(references.load(f"skin_{key}", "lesion"), "bce/") for key in SKIN]
    scans = predictions.load(tumors.SETTING, tumors.SETTING)
    targets = eyes, lesions, [gap_steps(scans, scans["matched"])]
    for ax, rows, size, title, step in zip(panels, targets, (3, 7, 3), ("Optic disc and cup", "Skin lesion", "Pancreatic tumor"), (20, 10, 5)):
        two_steps(ax, rows, size)
        ax.set_title(title, fontsize=7.5, pad=3)
        for axis in (ax.set_xticks, ax.set_yticks):
            axis([-step, 0, step])
        ax.tick_params(axis="y", pad=1.5)
    right.supxlabel("Change of the gap between two models (points)", fontsize=8, y=.07)
    panels[0].set_ylabel("Part from one step (points)", labelpad=1)
    panels[0].text(-3, 21, "Size and\nposition", color=SIZE_POSITION, fontsize=7, ha="right", va="center")
    panels[0].text(27, -7, "Shape", color=SHAPE, fontsize=7, ha="right", va="center")
    fig.canvas.draw()
    starts = [right.transSubfigure.inverted().transform(ax.get_tightbbox().corners())[:, 0].min() for ax in panels[1:]]
    for sub, letter, at in ((left, "a", 0), (middle, "b", 0), (right, "c", 0), *zip((right, right), "de", (x - .015 for x in starts))):
        sub.text(at, 1.0, letter, fontsize=PANEL, fontweight="bold", ha="left", va="top")
    return fig


def level_x(block, start):
    """Mean log size reached at every level of a start, relative to the raters."""
    return np.array(block["level_x"][start])


def band(ax, block, start, y, height, span):
    """One row of first places against reference size. Color is the winner's own size."""
    x, drawn = level_x(block, start), []
    for s in block["groups"]["all"]["starts"][start]["segments"]:
        first, last = s["from_level"], s["to_level"]
        lo = -span if first == 0 else (x[first - 1] + x[first]) / 2
        hi = span if last == len(x) - 1 else (x[last] + x[last + 1]) / 2
        lo, hi = np.clip((lo, hi), -span, span)
        if lo < hi:
            ax.barh(y, hi - lo, left=lo, height=height, color=model_color(block["x_of_models"][s["model"]]),
                    edgecolor="white", lw=.5)
            drawn.append((s["model"], lo, hi))
    return drawn


def raters_on_band(ax, block, y):
    """Every rater at the size they draw: a dot if the band names their first place, a cross if not."""
    x = level_x(block, "consensus")
    models = list(block["x_of_models"])
    curves = np.array([block["curves"]["consensus"][m] for m in models])
    for r, at in block["x_of_raters"].items():
        if r == "consensus":
            continue
        named = models[int(np.argmax([np.interp(at, x, c) for c in curves]))]
        hit = named == block["first_place"][r]
        ax.scatter(at, y, s=15 if hit else 13, marker="o" if hit else "x", color="white", lw=0 if hit else 1.1, zorder=4)


def figure2(d):
    settings = d["winner_by_size"]["settings"]
    cup = settings["refuge"]["cup"]
    span, ticks = .85, [.5, .7, 1, 1.4, 2]
    fig = plt.figure(figsize=(WIDTH, 3.55))
    left, right = fig.subfigures(1, 2, width_ratios=[1.06, 1], wspace=.02)
    ax, below = left.subplots(2, 1, height_ratios=[1.45, 1], sharex=True)
    x = level_x(cup, "consensus")
    winners = {s["model"] for s in cup["groups"]["all"]["starts"]["consensus"]["segments"]}
    for m, size in sorted(cup["x_of_models"].items(), key=lambda t: t[1]):
        y, first = np.array(cup["curves"]["consensus"][m]), m in winners
        ax.plot(x, y, color=model_color(size), lw=1.6 if first else .7, zorder=3 if first else 2)
        ax.scatter(size, np.interp(size, x, y), s=20 if first else 11, color=[model_color(size)], edgecolor="white",
                   lw=.7, zorder=5 if first else 4)
    for name, at, ha in (("unet_scratch", (-.8, 78.5), "left"), ("fpn_convnext", (-.1, 91.4), "right"),
                         ("segformer_b0", (.45, 85.5), "left")):
        ax.text(*at, ARCH[name], color=ink(model_color(max(cup["x_of_models"][name], -.3))), fontsize=7, ha=ha,
                va="center")
    ax.set(ylim=(55, 94), ylabel="Mean Dice (%)")
    raters = [r for r in sorted(cup["x_of_raters"], key=cup["x_of_raters"].get) if r != "consensus"]
    band(below, cup, "consensus", 0, .8, span)
    raters_on_band(below, cup, 0)
    for k, r in enumerate(raters):
        band(below, cup, r, k + 1.3, .8, span)
    below.set(yticks=[0, *np.arange(len(raters)) + 1.3], yticklabels=["Majority vote", *raters],
              ylim=(len(raters) + .8, -.5), xlabel="Reference size (raters' mean = 1)", xlim=(-span, span))
    below.set_ylabel("Outline scaled up and down", labelpad=2, fontsize=7)
    others = right.subplots()
    names = []
    for s, title in SETTINGS.items():
        for t in ("cup", "disc"):
            if (s, t) != ("refuge", "cup"):
                y = len(names)
                band(others, settings[s][t], "consensus", y, .7, span)
                raters_on_band(others, settings[s][t], y)
                names.append((y, f"{title}, {t}"))
    others.set(yticks=[n[0] for n in names], yticklabels=[n[1] for n in names], ylim=(names[-1][0] + .6, -.6),
               xlim=(-span, span), xlabel="Reference size (raters' mean = 1)")
    for a in (below, others):
        a.tick_params(axis="y", length=0)
        a.spines["left"].set_visible(False)
        size_axis(a, ticks)
    bar = right.colorbar(plt.cm.ScalarMappable(SIZE_NORM, RAMP), ax=others, location="top", aspect=38, shrink=.62, pad=.02)
    bar.set_ticks(np.log([.7, 1, 1.4]), labels=["0.7", "1", "1.4"])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, pad=1.5)
    bar.set_label("Size the leading model draws", fontsize=7, labelpad=3)
    for sub, letter in ((left, "a"), (right, "b")):
        sub.text(.0, 1.0, letter, fontsize=PANEL, fontweight="bold", ha="left", va="top")
    return fig


def figure3(d):
    data = sizes.load("refuge", "cup")
    pull = sizes.contested_in_example(data)[0]
    (before, after), (large, small) = cup_masks("refuge", sizes.typical_image(data), sizes.EXAMPLE["raters"], sizes.EXAMPLE["models"])
    middle = planar.redraw(before, after, "size_position")
    fig = plt.figure(figsize=(WIDTH, 2.02))
    left, center, right = fig.subfigures(1, 3, width_ratios=[1.18, .9, 1.06], wspace=.02)
    axes = left.subplots(1, 2, gridspec_kw=dict(wspace=.03))
    y, x = np.nonzero(before | after | large | small)
    cx, cy, half = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2, max(np.ptp(x), np.ptp(y)) / 2 * 1.08
    dark, pale = model_color(.4), model_color(-.12)
    for ax, old, new, title, color in ((axes[0], before, middle, "Size and position\nchange", SIZE_POSITION),
                                       (axes[1], middle, after, "Shape changes", SHAPE)):
        help_large = (large.astype(int) - small) * (new.astype(int) - old)
        picture = np.ones((*old.shape, 3))
        picture[old != new] = to_rgb(LIGHT)
        picture[help_large > 0], picture[help_large < 0] = dark[:3], pale[:3]
        ax.imshow(picture, interpolation="nearest")
        for mask in (old, new):
            ax.contour(mask, [.5], colors=[OTHER], linewidths=.7)
        ax.set(xlim=(cx - half, cx + half), ylim=(cy + half, cy - half), xticks=[], yticks=[], aspect="equal")
        ax.spines[:].set_visible(False)
        ax.set_title(title, color=color, fontsize=7.5, pad=2, linespacing=1.05)
        n = (help_large > 0).sum(), (help_large < 0).sum()
        ax.set_xlabel(f"{n[0]} pixels for SegFormer\n{n[1]} for FPN-ConvNeXt", fontsize=6.5, labelpad=2)

    rows = center.subplots(2, 1, sharex=True, gridspec_kw=dict(hspace=.08))
    edges = np.arange(-30, 50.1, 2)
    for ax, x, name, color, at in zip(rows, pull.T, ("Size and\nposition", "Shape"), (SIZE_POSITION, SHAPE), (30, 30)):
        ax.hist(np.clip(x, -29.9, 49.9), bins=edges if color == SIZE_POSITION else np.arange(-30, 50.1, .5), color=color, lw=0)
        ax.axvline(0, color=INK, lw=.6)
        ax.text(at, .82, name, transform=ax.get_xaxis_transform(), color=color, fontsize=7, ha="center", va="center", linespacing=1.05)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    rows[1].set(xlim=(-30, 50), xticks=[-20, 0, 20, 40], xlabel="Net contested area per image\n(% of mean cup area)")
    center.supylabel("Images", fontsize=8, y=.62)

    ax = right.subplots()
    for name, structures in d["disputed_area"]["settings"].items():
        for t, block in structures.items():
            if name == "riga_taught":
                continue
            steps = block["groups"]["all"]["steps"]
            ends = np.array([[steps[step][key]["value"] for key in ("gross_pct", "remaining_pct")] for step in ("size_position", "shape")])
            ax.plot(*ends.T, color=OTHER, lw=.6, zorder=1)
            for point, color in zip(ends, (SIZE_POSITION, SHAPE)):
                ax.scatter(*point, s=20 if t == "cup" else 17, marker="o" if t == "cup" else "s", lw=.8, zorder=2,
                           facecolor=color if t == "cup" else "white", edgecolor="white" if t == "cup" else color)
    ax.set(xscale="log", yscale="log", xlim=(.6, 17), ylim=(1.8, 60),
           xlabel="Contested area\n(% of mean target area)", ylabel="Left after canceling (%)")
    ax.set_xticks([1, 3, 10], ["1", "3", "10"])
    ax.set_yticks([3, 10, 30], ["3", "10", "30"])
    ax.minorticks_off()
    ax.legend([Line2D([], [], ls="", marker="o", ms=4.5, color=OTHER), Line2D([], [], ls="", marker="s", ms=4, mfc="white", mec=OTHER, mew=.8)],
              ["Optic cup", "Optic disc"], loc="lower right", handletextpad=.1, borderaxespad=.1, labelspacing=.3)
    for sub, letter in ((left, "a"), (center, "b"), (right, "c")):
        sub.text(.0, 1.0, letter, fontsize=PANEL, fontweight="bold", ha="left", va="top")
    return fig


SCANNERS = ("utrecht", "singapore", "ge3t")
MARKS = dict(cup=("o", 22, True, "Optic cup"), disc=("s", 17, False, "Optic disc"), lesion=("^", 25, False, "Skin lesion"),
             tumor=("X", 26, True, "Pancreatic tumor"), white=("v", 25, True, "White-matter lesion"), organ=("D", 14, False, "Organ in CT"))
# Voxels of the many small lesions of the brain are added in the order of the model's probabilities, pixels elsewhere by distance.
RESIZED = dict(white="size_by_probability")


def mark(ax, x, y, target, scale=1.0, new=False, **more):
    """One target's points. Every panel gives a target the same marker, filled or open, with a dark edge on data that served as a test.

    The many small lesions of the brain, for which the law was not derived, are gray.
    """
    marker, size, filled, name = MARKS[target]
    ax.scatter(x, y, s=size * scale, marker=marker, facecolor=(OTHER if target == "white" else SIZE_POSITION) if filled else "white",
               edgecolor=INK if new else "white" if filled else SIZE_POSITION,
               lw=(1. if new else .5 if filled else .8) * scale**.5, label=name, **more)


def figure4(d):
    """The law with nothing fitted: the gain from resizing by the size ratio, the changes in gaps, and published tables."""
    fig = plt.figure(figsize=(WIDTH, 2.35))
    left, middle, right = fig.subfigures(1, 3, width_ratios=[1.04, 1, 1.04], wspace=.02)

    ax = left.subplots()
    ratio = np.geomspace(.36, 2.7, 200)
    ax.plot(np.log(ratio), 100 / (4 * np.pi) * np.log(ratio)**2, color=RAW, lw=1.1, zorder=2)
    white = d["wmh_reference_change"]["settings"]
    blocks = [(t, block) for structures in d["model_change"]["settings"].values() for t, block in structures.items()] + [
        ("white", white[scanner]) for scanner in SCANNERS] + [("tumor", d["tumor_change"])]
    lowest, highest = -.25, 6.6
    for z, t in enumerate(("white", "lesion", "cup", "disc", "tumor")):
        rows = [row for key, block in blocks if key == t for row in block["size_mismatch"]["rows"]]
        gains = [row[RESIZED.get(t, "size_by_median")]["gain_pp"] * (1 - row["mean_dice_pct"] / 100) for row in rows]
        mark(ax, np.log([row["median_area_ratio"] for row in rows]), gains, t, .45, zorder=3 + z)
        lowest, highest = min(lowest, min(gains) - .25), max(highest, max(gains) + .25)
    ax.text(np.log(.455), 6.05, "Law", fontsize=7, color=ink(RAW), va="center")
    ax.set(ylim=(lowest, highest), xlim=np.log([.36, 2.75]), xlabel="Area of the rater / of the model, median",
           ylabel="Gain from resizing by this ratio\n" + r"$\times$ (1 $-$ Dice), points")
    size_axis(ax, [.5, .7, 1, 1.4, 2])
    handles = dict(zip(*ax.get_legend_handles_labels()[::-1]))
    ax.legend(handles.values(), handles, loc="upper center", bbox_to_anchor=(.5, .97),
              handletextpad=.1, borderaxespad=.1, labelspacing=.3)

    settings = d["coefficient"]["settings"]
    point = lambda s, t, g="all": [settings[s][t]["groups"][g][key] for key in ("expected_rms_pp", "actual_rms_pp")]
    ax = middle.subplots()
    limits = np.array([.028, 16])
    ax.fill_between(limits, limits / 2, limits * 2, color=FILL, lw=0, zorder=0)
    ax.plot(limits, limits, color=OTHER, lw=.8, zorder=1)
    for s, structures in settings.items():
        for t in structures:
            mark(ax, *point(s, t), t, new=s == "riga_taught", zorder=3 + (s == "riga_taught"))
    organs = np.array([[b["groups"]["all"][key] for key in ("expected_rms_pp", "actual_rms_pp")] for b in d["abdominal_ct"]["organs"].values()])
    mark(ax, *organs.T, "organ", zorder=3)
    ax.annotate("Organs in CT", organs[-1], xytext=(5, -3), textcoords="offset points", fontsize=LABEL, color=INK, va="center")
    for scanner in SCANNERS:
        product = white[scanner]["size_product"]["all"]
        mark(ax, product["expected_rms_pp"], product["actual_rms_pp"], "white", new=True, zorder=4)
    product = d["tumor_change"]["coefficient"]["by_median_volume"]["all"]
    mark(ax, product["expected_rms_pp"], product["actual_rms_pp"], "tumor", 1.3, new=True, zorder=5)
    # The same raters and trained models on images from another camera.
    for t in ("cup", "disc"):
        ax.annotate("", point("refuge", t), point("refuge_source", t), zorder=2,
                    arrowprops=dict(arrowstyle="->", lw=.9, color=RAW, shrinkA=4, shrinkB=4))
    ax.set(xscale="log", yscale="log", xlim=limits, ylim=(.04, 16),
           xlabel="Expected typical change (points)", ylabel="Actual typical change (points)")
    for axis in (ax.set_xticks, ax.set_yticks):
        axis([.1, 1, 10], ["0.1", "1", "10"])
    ax.minorticks_off()

    ax = right.subplots()
    tables = d["published_tables"]["tables"]
    ax.axhline(0, color=LIGHT, lw=.7, zorder=0)
    ax.axvline(0, color=LIGHT, lw=.7, zorder=0)
    ax.axline((0, 0), slope=1, color=OTHER, lw=.8, zorder=1)
    for key, (name, marker, size, filled) in PUBLISHED.items():
        q = tables[key]
        ax.scatter(np.ravel(q["expected_pp"]), np.ravel(q["actual_pp"]), s=size, marker=marker, color=SIZE_POSITION if filled else "white",
                   edgecolor="white" if filled else SIZE_POSITION, lw=.5 if filled else .8, zorder=3 + filled, label=name)
    ax.legend(loc="lower right", handletextpad=.1, borderaxespad=.1, labelspacing=.3)
    ax.set(xlim=(-6, 6.8), ylim=(-9.6, 10.4), xlabel="Expected from raters' sizes (points)",
           ylabel="Published score, model and\nrater means removed (points)")
    ax.set_yticks([-5, 0, 5, 10])
    for sub, letter in ((left, "a"), (middle, "b"), (right, "c")):
        sub.text(.0, 1.0, letter, fontsize=PANEL, fontweight="bold", ha="left", va="top")
    return fig


def order_of_models(ax, block, version, raters, sizes):
    """Scores of all models under every rater, less their mean, with raters from small to large."""
    scores = block["changed_predictions"]["all"][version]["scores_pct"]
    table = np.array([[scores[m][r] for r in raters] for m in sizes])
    for m, row in zip(sizes, table - table.mean(axis=0)):
        ax.plot(range(len(raters)), row, color=model_color(sizes[m]), lw=1.3, marker="o", ms=3.2, mec="white", mew=.5, zorder=3, label=ARCH[m])


def figure5(d):
    """The order of the models before and after matching, and what helps when the rater changes."""
    changes = d["model_change"]["settings"]
    by_size = d["winner_by_size"]["settings"]["refuge"]["cup"]
    raters = [r for r in sorted(by_size["x_of_raters"], key=by_size["x_of_raters"].get) if r != "consensus"]
    sizes = dict(sorted(by_size["x_of_models"].items(), key=lambda q: q[1]))
    fig = plt.figure(figsize=(WIDTH, 2.45))
    left, right = fig.subfigures(1, 2, width_ratios=[1.28, 1], wspace=.02)
    pair = left.subplots(1, 2, sharey=True, gridspec_kw=dict(wspace=.05))
    for ax, version, title in zip(pair, ("as_drawn", "rater_size_position"), ("Predictions as they are", "Size and position matched")):
        order_of_models(ax, changes["refuge"]["cup"], version, raters, sizes)
        ax.plot([-.3, len(raters) - .7], [0, 0], color=LIGHT, lw=.7, zorder=0)      # ends before the names of the models
        ax.set_title(title, fontsize=7.5, pad=3)
        ax.set_xticks(range(len(raters)), raters)
        ax.set_xlabel("Rater, from small to large outlines")
    pair[0].set_ylabel("Dice minus mean of all models (points)", labelpad=1)
    pair[1].set_xlim(-.4, len(raters) + 3.5)
    label_line_ends(pair[1], [line for line in pair[1].lines if len(line.get_xdata()) == len(raters)])

    ax = right.subplots()
    tuned = {s: block["fixed"]["all"]["fine_tuned"] for s, block in d["fine_tuning"]["settings"].items()}
    rows = [(SETTINGS[s], changes[s]["cup"]["resized_for_a_rater"]["groups"]["all"]["gain"], tuned.get(s)) for s in SETTINGS]
    rows += [(name, changes[f"skin_{key}"]["lesion"]["resized_for_a_rater"]["groups"]["all"]["gain"], None) for key, name in SKIN.items()]
    y = np.arange(len(rows)) + .6 * (np.arange(len(rows)) >= len(SETTINGS))
    ax.axvline(0, color=LIGHT, lw=.7, zorder=0)
    for at, (_, gain, few_tuned) in zip(y, rows):
        best, sized = gain["best_model"]["all_images"], gain["resized"]["few"]["5"]
        ax.plot(sized["ci95_pp"], [at, at], color=SIZE_POSITION, lw=1, zorder=2)
        ax.scatter(best["mean_pp"], at, s=46, marker="|", color=RAW, lw=1.5, zorder=3)
        ax.scatter(sized["mean_pp"], at, s=22, color=SIZE_POSITION, edgecolor="white", lw=.6, zorder=4)
        if few_tuned is not None:
            ax.plot(few_tuned["ci95_pp"], [at, at], color=RAW, lw=.9, zorder=2)
            ax.scatter(few_tuned["mean_pp"], at, s=20, facecolor="white", edgecolor=RAW, lw=.9, zorder=3)
    ax.set(yticks=y, yticklabels=[row[0] for row in rows], ylim=(y[-1] + .7, -.7), xlabel="Dice gained (points)")
    keys = [Line2D([], [], ls="", marker="|", ms=7, color=RAW, mew=1.5, label="Best model"),
            Line2D([], [], ls="", marker="o", ms=4.7, color=SIZE_POSITION, mec="white", mew=.6, label="Resized, 5 images"),
            Line2D([], [], ls="", marker="o", ms=4.5, color="white", mec=RAW, mew=.9, label="Fine-tuned, 5 images")]
    ax.legend(handles=keys, loc="center right", bbox_to_anchor=(1, .47), handletextpad=.1, borderaxespad=.1, labelspacing=.35)
    ax.tick_params(axis="y", length=0)
    for sub, letter in ((left, "a"), (right, "b")):
        sub.text(.0, 1.0, letter, fontsize=PANEL, fontweight="bold", ha="left", va="top")
    return fig


def write(results, folder):
    """Draw every figure whose data are there as a PDF and a PNG into ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    set_style()
    for number, draw in enumerate((figure1, figure2, figure3, figure4, figure5), 1):
        try:
            figure = draw(results)
        except FileNotFoundError as error:
            print(f"Figure {number} left out: {error}")
            continue
        figure.savefig(folder / f"figure{number}.pdf", metadata={"CreationDate": None})
        figure.savefig(folder / f"figure{number}.png", dpi=300)
        plt.close(figure)
