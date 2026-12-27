"""The six figures of the paper."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb
from matplotlib.lines import Line2D
import numpy as np

from analysis import common, predictions, references, sizes, tumors
from redraw import planar
from redraw.levels import GRID

WIDTH = 522 / 72.27                 # inches of a full page width
LABEL, PANEL = 7, 9                 # font sizes in points
# One color per meaning in all figures.
SIZE_POSITION = "#008A72"           # a step that changes size and position
SHAPE = "#C24E0E"                   # a step that changes the shape
CONTROL = OTHER = "#96A7B8"         # random pixels in the place of shape, context
RAW = "#586878"                     # models as they are
INK, LIGHT, FILL = "#26313b", "#dfe4e9", "#e6eaee"
# Six shades in even steps, from the model that draws smallest to the one that draws largest. Two of them stand for the example models.
SHADES = LinearSegmentedColormap.from_list("model_size", ("#dcd8f2", "#b9b1e3", "#8a7ecb", "#5a4aa6", "#2b1d63"))(np.linspace(.12, 1, 6))
DARK, PALE = SHADES[5], SHADES[2]
ARCH = dict(deeplabv3_r50="DeepLabV3", fpn_convnext="FPN-ConvNeXt", nnunet_2d="nnU-Net style",
            segformer_b0="SegFormer", unet_r34="U-Net, ResNet-34", unet_scratch="U-Net from scratch")
SETTINGS = dict(refuge="REFUGE, new camera", refuge_source="REFUGE, training camera",
                chaksu_to_refuge="Chákṣu to REFUGE", refuge_to_chaksu="REFUGE to Chákṣu",
                chaksu="Chákṣu", riga="RIGA+")
SKIN = dict(T2_T1="Semi-automatic and polygon", T2_T3="Semi-automatic and automatic", T1_T3="Polygon and automatic")
# The data set of each example in Figure 1, and what the figure calls its two models.
EXAMPLES = dict(refuge=("REFUGE", ("SegFormer", "FPN-ConvNeXt")), riga_taught=("RIGA+", ("R2's model", "R5's model")))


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
    """Name several lines beside their ends, moved apart so that the names do not overlap, with a thin line to each name.

    Set the range of the axis first.
    """
    ax.figure.canvas.draw()
    at = lambda line: ax.transData.transform((line.get_xdata()[-1], line.get_ydata()[-1]))[1] * 72 / ax.figure.dpi
    lines = sorted(lines, key=at)
    ends, placed = [at(line) for line in lines], []
    for y in ends:
        placed.append(max(y, placed[-1] + LABEL * 1.3) if placed else y)
    down = (sum(ends) - sum(placed)) / len(ends)
    for line, y, new in zip(lines, ends, placed):
        ax.annotate(line.get_label(), (line.get_xdata()[-1], line.get_ydata()[-1]), xytext=(14, new + down - y), textcoords="offset points",
                    va="center", ha="left", fontsize=LABEL, color=ink(line.get_color()),
                    arrowprops=dict(arrowstyle="-", lw=.5, color=line.get_color(), shrinkA=0, shrinkB=2, relpos=(0, .5)))


def shades(own):
    """A color for each of six models, which come in the order of the sizes that they draw."""
    return dict(zip(own, SHADES, strict=True))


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

    The masks lead from the first rater over the first rater's shape with the size and position of the second to the second rater.
    With shapes_differ, only the half of the images counts whose two outlines agree less once size and position are the same.
    """
    data = references.load(setting, "cup")
    gaps = references.example_gaps(data, raters, models)
    there = data["pairs"].tolist().index([list(data["raters"]).index(r) for r in raters])
    alike = data["agreement"][:, 1 + planar.METHODS.index("size_position"), there]
    for case in ((gaps - gaps.mean(0))**2).sum(1).argsort():
        (one, two), outlines = cup_masks(setting, case, raters, models)
        drawn = [one, planar.redraw(two, one, "size_position"), planar.redraw(one, two, "size_position"), two]
        inside = not any(m[[0, -1]].any() or m[:, [0, -1]].any() for m in drawn + outlines)
        if inside and not (shapes_differ and alike[case] > np.median(alike)):
            return [drawn[k] for k in (0, 2, 3)], outlines, gaps.mean(0)[[0, 2, 3]]


def draw_example(figure, masks, outlines, means, raters, models):
    """The reference in gray on its way from one rater to the other, under the outlines of two models, with the leader over all images."""
    width, height = (72 * v for v in figure.bbox.size / figure.dpi)
    side, gap, bottom = 62, 34, 19                              # points
    y, x = np.nonzero(np.logical_or.reduce(masks + outlines))
    cx, cy, half = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2, max(np.ptp(x), np.ptp(y)) / 2 * 1.04
    line = [DARK, PALE]
    one, two = raters
    steps = (None, ("Step 1", "size,\nposition", SIZE_POSITION), ("Step 2", "shape", SHAPE))
    for k, (mask, name, step) in enumerate(zip(masks, (one, f"Shape of {one}, size\nand position of {two}", two), steps)):
        ax = figure.add_axes([(5 + k * (side + gap)) / width, bottom / height, side / width, side / height])
        ax.contourf(mask, [.5, 1.5], colors=[LIGHT])
        ax.contour(mask, [.5], colors=[OTHER], linewidths=.8)
        for outline, color in zip(outlines, line):
            ax.contour(outline, [.5], colors=[color], linewidths=1.0)
        ax.set(xlim=(cx - half, cx + half), ylim=(cy + half, cy - half), xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
        leader = int(means[k] < 0)
        write = dict(transform=ax.transAxes, ha="center", fontsize=7, linespacing=1.05)
        ax.text(.5, 1.03, name, va="bottom", color=INK, **write)
        ax.text(.5, -.03, f"{models[leader]}\nleads by {abs(means[k]):.1f}", va="top", color=ink(line[leader]), fontweight="bold", **write)
        if step:
            name, what, color = step
            middle = -gap / side / 2
            ax.annotate("", (middle + .2, .5), xytext=(middle - .2, .5), xycoords="axes fraction", textcoords="axes fraction",
                        arrowprops=dict(arrowstyle="-|>", lw=1.4, color=color, shrinkA=0, shrinkB=0, mutation_scale=8), annotation_clip=False)
            ax.text(middle, .56, name, va="bottom", color=color, fontweight="bold", **write)
            ax.text(middle, .43, what, va="top", color=color, **write)


def gap_steps(data, redrawn, at_random, prefix=""):
    """How the gap between two models changes from one rater to another: in full, with size and position, with shape after that, and with
    as many random pixels in the place of shape.

    ``redrawn`` holds the Dice against the first rater of every pair with the size and position of the second, and ``at_random`` that
    of the control.
    """
    names = [m for m in np.unique(data["models"]) if m.startswith(prefix)]
    seeds = [np.flatnonzero(data["models"] == m) for m in names]
    average = lambda x: 100 * np.stack([x[:, k].astype(float).mean((0, 1)) for k in seeds])
    native, midway, control = map(average, (data["native"], redrawn, at_random))
    i, j = np.triu_indices(len(names), 1)
    a, b = data["pairs"].T
    gap = lambda x: x[i] - x[j]
    return tuple(np.ravel(x) for x in (gap(native[:, b] - native[:, a]), gap(midway - native[:, a]), gap(native[:, b] - midway),
                                       gap(native[:, b] - control)))


def two_steps(ax, rows, size):
    """Every change of a gap against the part that each of the two steps brings, and that random pixels bring in the place of shape."""
    full, first, second, control = (np.concatenate(x) for x in zip(*rows))
    limit = 1.06 * max(np.abs(full).max(), np.abs(first).max())
    ax.plot([-limit, limit], [-limit, limit], color=OTHER, lw=.6, zorder=0)
    ax.axhline(0, color=OTHER, lw=.6, zorder=0)
    for part, color in ((control, CONTROL), (first, SIZE_POSITION), (second, SHAPE)):
        ax.scatter(full, part, s=size, color=color, lw=0, alpha=.45 if len(full) > 500 else .8, rasterized=True, zorder=2)
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")


def figure1(d):
    """The order of two models changes with the size and position of the reference, and hardly with its shape."""
    fig = plt.figure(figsize=(WIDTH, 3.5))
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.42, 2.0], hspace=0)
    halves = top.subfigures(1, 2, wspace=0)
    for sub, letter, (setting, (data, names)) in zip(halves, "ab", EXAMPLES.items()):
        raters, models = references.EXAMPLES[setting]
        masks, outlines, means = example(setting, raters, models, shapes_differ=letter == "b")
        draw_example(sub, masks, outlines, means, raters, names)
        sub.text(0, 1.0, letter, fontsize=PANEL, fontweight="bold", ha="left", va="top")
        sub.text(.045, .995, f"Optic cup, {data}", fontsize=8, ha="left", va="top")

    def in_plane(setting, structure, prefix=""):
        data = references.load(setting, structure)
        redrawn = references.with_random_control(data)
        return gap_steps(data, *(redrawn[:, :, references.REPORTED.index(way)] for way in ("size_position", "random_pixels")), prefix)

    scans = predictions.load(tumors.SETTING, tumors.SETTING)
    targets = ([in_plane(s, t) for s in SETTINGS for t in ("cup", "disc")], [in_plane(f"skin_{key}", "lesion", "bce/") for key in SKIN],
               [gap_steps(scans, scans["matched"], tumors.control(scans, "matched")[1])])
    panels = bottom.subplots(1, 3, gridspec_kw=dict(wspace=.06))
    titles = "Optic disc and cup", "Skin lesion", "Pancreatic tumor"
    for ax, rows, size, title, step, letter in zip(panels, targets, (4, 10, 4), titles, (20, 10, 5), "cde"):
        two_steps(ax, rows, size)
        ax.set_title(title, pad=3)
        for axis in (ax.set_xticks, ax.set_yticks):
            axis([-step, 0, step])
        ax.tick_params(axis="y", pad=1.5)
        ax.text(-.16, 1.1, letter, transform=ax.transAxes, fontsize=PANEL, fontweight="bold", ha="left", va="top")
    panels[1].set_xlabel("Change of the gap between two models when the rater changes (points)")
    panels[0].set_ylabel("Change in each step (points)", labelpad=1)
    panels[0].text(-4, 21, "Step 1: size\nand position", color=SIZE_POSITION, fontsize=7, ha="right", va="center")
    panels[0].text(29, -5, "Step 2: shape", color=SHAPE, fontsize=7, ha="right", va="center")
    panels[0].text(29, 8, "Random\npixels", color=ink(CONTROL), fontsize=7, ha="right", va="center")
    return fig


def level_x(block, start, size):
    """Log total area of a reference at every level, relative to the majority vote. As drawn, the outlines have this size."""
    return np.array(block["level_x"][start]) - block["x_of_raters"][start] + size


def own_sizes(d, setting, structure):
    """Log total area of every model relative to the majority vote, from small to large."""
    models = d["model_change"]["settings"][setting][structure]["matched_scores"]["all"]["models"]
    return dict(sorted(((m, float(np.log(x["size_relative_to_reference"]))) for m, x in models.items()), key=lambda q: q[1]))


def by_size(drawn):
    """The raters from small to large."""
    return [r for r in sorted(drawn, key=drawn.get) if r != "consensus"]


def band(ax, block, start, size, y, height, span, colors):
    """One row of first places against reference size, in the color of the model that comes first."""
    x, drawn = level_x(block, start, size), []
    for s in block["groups"]["all"]["starts"][start]["segments"]:
        first, last = s["from_level"], s["to_level"]
        lo = -span if first == 0 else (x[first - 1] + x[first]) / 2
        hi = span if last == len(GRID) - 1 else (x[last] + x[last + 1]) / 2
        lo, hi = np.clip((lo, hi), -span, span)
        if lo < hi:
            ax.barh(y, hi - lo, left=lo, height=height, color=colors[s["model"]], edgecolor="white", lw=.5)
            drawn.append((s["model"], lo, hi))
    return drawn


def figure3(d):
    """First place passes to models that draw larger as the reference grows."""
    cup, own, drawn = d["winner_by_size"]["settings"]["refuge"]["cup"], own_sizes(d, "refuge", "cup"), sizes.reference_sizes(d, "refuge", "cup")
    span, ticks, colors = .85, [.5, .7, 1, 1.4, 2], shades(own)
    fig = plt.figure(figsize=(.8 * WIDTH, 3.4))
    ax, below = fig.subplots(2, 1, height_ratios=[1.35, 1], sharex=True)
    x = level_x(cup, "consensus", drawn["consensus"])
    winners = {s["model"] for s in cup["groups"]["all"]["starts"]["consensus"]["segments"]}
    inside = np.concatenate([[-span], x[np.abs(x) < span], [span]])
    for m, size in own.items():
        y, first = np.array(cup["curves"]["consensus"][m]), m in winners
        ax.plot(inside, np.interp(inside, x, y), color=colors[m], lw=1.7 if first else .8, zorder=3 if first else 2, label=ARCH[m])
        ax.scatter(size, np.interp(size, x, y), s=22 if first else 11, color=[colors[m]], edgecolor="white",
                   lw=.7, zorder=5 if first else 4)
    ax.text(-.8, 79, ARCH["unet_scratch"], color=ink(colors["unet_scratch"]), fontsize=7, ha="left", va="center")
    ax.set(ylim=(55, 94), xlim=(-span, span), ylabel="Mean Dice (points)")
    label_line_ends(ax, [line for line in ax.lines if line.get_ydata()[-1] > 55])
    raters, leads = by_size(drawn), {}
    for k, r in enumerate(["consensus", *raters]):
        at = k + .3 * (k > 0)
        for name, lo, hi in band(below, cup, r, drawn[r], at, .8, span, colors):
            if r == "consensus":
                leads = {**leads, (lo, hi): name}
            elif hi - lo < .3 or name == next(m for (low, high), m in leads.items() if low <= (lo + hi) / 2 <= high):
                continue                                                # too narrow for a name, or the same model as in the top row
            right = drawn[r] - .04 if r != "consensus" and lo < drawn[r] < hi else hi       # left of the white dot
            below.text((lo + right) / 2, at + .03, ARCH[name], color="white" if colors[name][0] < .65 else INK, fontsize=6.5,
                       ha="center", va="center")
        if r != "consensus":
            below.scatter(drawn[r], at, s=17, color="white", edgecolor=INK, lw=.7, zorder=4)
    below.set(yticks=[0, *np.arange(len(raters)) + 1.3], yticklabels=["Majority vote", *raters], ylim=(len(raters) + .8, -.5),
              xlabel="Total area of the resized reference (majority vote = 1)", xlim=(-span, span), ylabel="Reference")
    below.tick_params(axis="y", length=0)
    below.spines["left"].set_visible(False)
    size_axis(below, ticks)
    fig.align_ylabels([ax, below])
    for a, letter, at in ((ax, "a", 1.0), (below, "b", 1.03)):
        a.text(-.187, at, letter, transform=a.transAxes, fontsize=PANEL, fontweight="bold", ha="left", va="top")
    return fig


def figure2(d):
    """Size and position move contested pixels one way in most images, shape moves them both ways and cancels."""
    data, names = sizes.load("refuge", "cup"), sizes.EXAMPLE["raters"]
    pull = sizes.contested_in_example(data)[0]
    (before, after), (large, small) = cup_masks("refuge", sizes.typical_image(data), names, sizes.EXAMPLE["models"])
    middle = planar.redraw(before, after, "size_position")
    fig = plt.figure(figsize=(WIDTH, 2.02))
    left, center, right = fig.subfigures(1, 3, width_ratios=[1.18, .9, 1.06], wspace=.02)
    axes = left.subplots(1, 2, gridspec_kw=dict(wspace=.03))
    y, x = np.nonzero(before | after | large | small)
    cx, cy, half = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2, max(np.ptp(x), np.ptp(y)) / 2 * 1.08
    for ax, old, new, title, color in ((axes[0], before, middle, "Size and position\nchange", SIZE_POSITION),
                                       (axes[1], middle, after, "Shape changes", SHAPE)):
        help_large = (large.astype(int) - small) * (new.astype(int) - old)
        picture = np.ones((*old.shape, 3))
        picture[old != new] = to_rgb(FILL)
        picture[help_large > 0], picture[help_large < 0] = DARK[:3], PALE[:3]
        ax.imshow(picture, interpolation="nearest")
        for mask in (old, new):
            ax.contour(mask, [.5], colors=[OTHER], linewidths=.7)
        ax.set(xlim=(cx - half, cx + half), ylim=(cy + half, cy - half), xticks=[], yticks=[], aspect="equal")
        ax.spines[:].set_visible(False)
        ax.set_title(title, color=color, fontsize=7.5, pad=2, linespacing=1.05)
        n = (help_large > 0).sum(), (help_large < 0).sum()
        ax.set_xlabel(f"{n[0]} pixels favor SegFormer,\n{n[1]} FPN-ConvNeXt", fontsize=6.8, labelpad=2)
    axes[0].text(cx, cy, names[0], color=INK, fontsize=7, ha="center", va="center")                          # in the small outline
    axes[0].text(.93, .97, names[1], transform=axes[0].transAxes, color=INK, fontsize=7, ha="right", va="top")    # outside the large one

    rows = center.subplots(2, 1, sharex=True, gridspec_kw=dict(hspace=.08))
    edges = np.arange(-30, 50.1, 2)
    for ax, x, name, color, count in zip(rows, pull.T, ("Size and\nposition", "Shape"), (SIZE_POSITION, SHAPE), (50, 200)):
        ax.hist(np.clip(x, -29.9, 49.9), bins=edges if color == SIZE_POSITION else np.arange(-30, 50.1, .5), color=color, lw=0)
        ax.axvline(0, color=INK, lw=.6, zorder=.5 if name == "Shape" else 2)
        ax.text(30, .82, name, transform=ax.get_xaxis_transform(), color=color, fontsize=7, ha="center", va="center", linespacing=1.05)
        ax.set_yticks([0, count])
    rows[1].set(xlim=(-30, 50), xticks=[-20, 0, 20, 40], xlabel="Area favoring SegFormer minus\nFPN-ConvNeXt (% of mean cup area)")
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
    ax.set(xscale="log", yscale="log", xlim=(.6, 17), ylim=(1.8, 60), xlabel="Contested area\n(% of mean target area)",
           ylabel="Left after canceling\n(% of contested area)")
    ax.text(.66, 17, "Shape", color=SHAPE, fontsize=7, ha="left", va="center")
    ax.text(.66, 47, "Size and\nposition", color=SIZE_POSITION, fontsize=7, ha="left", va="center", linespacing=1.05)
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
             tumor=("X", 26, True, "Pancreatic tumor"), white=("v", 25, True, "White-matter lesion"))
LIMIT = np.log(1.5)                         # largest mismatch in log size at which the law is used


def mark(ax, x, y, target, scale=1.0, **more):
    """One target's points, with the same marker in both panels. The many small lesions of the brain, for which the law was not derived, are gray."""
    marker, size, filled, name = MARKS[target]
    ax.scatter(x, y, s=size * scale, marker=marker, facecolor=(OTHER if target == "white" else SIZE_POSITION) if filled else "white",
               edgecolor="white" if filled else SIZE_POSITION, lw=(.5 if filled else .8) * scale**.5, label=name, **more)


def figure4(d):
    """Sizes tell how much gaps change and what resizing gains."""
    fig = plt.figure(figsize=(.8 * WIDTH, 2.86))
    above, row = fig.subfigures(2, 1, height_ratios=[.36, 2.5], hspace=0)
    left, right = row.subfigures(1, 2, wspace=.03)
    keys = [Line2D([], [], ls="", marker=marker, ms=size**.5, mfc=(OTHER if t == "white" else SIZE_POSITION) if filled else "white",
                   mec="white" if filled else SIZE_POSITION, mew=.5 if filled else .8, label=name)
            for t in ("cup", "tumor", "disc", "white", "lesion") for marker, size, filled, name in [MARKS[t]]]
    above.legend(handles=keys, loc="upper center", bbox_to_anchor=(.53, 1), ncols=3, handletextpad=.1, columnspacing=1.8, labelspacing=.3,
                 borderaxespad=0)

    settings = d["coefficient"]["settings"]
    point = lambda s, t, g="all": [settings[s][t]["groups"][g][key] for key in ("expected_rms_pp", "actual_rms_pp")]
    ax = left.subplots()
    limits = np.array([.028, 16])
    ax.fill_between(limits, limits / 2, limits * 2, color=FILL, lw=0, zorder=0)
    ax.plot(limits, limits, color=OTHER, lw=.8, zorder=1)
    for s, structures in settings.items():
        for t in structures:
            mark(ax, *point(s, t), t, zorder=3)
    for scanner in SCANNERS:
        product = d["wmh_reference_change"]["settings"][scanner]["size_product"]["all"]
        mark(ax, product["expected_rms_pp"], product["actual_rms_pp"], "white", zorder=4)
    product = d["tumor_change"]["coefficient"]["by_median_volume"]["all"]
    mark(ax, product["expected_rms_pp"], product["actual_rms_pp"], "tumor", 1.3, zorder=5)
    # The two groups of models that the introduction compares on the same images and raters, and the models that each learned from one rater.
    for s, name, at in (("refuge", "trained on\nREFUGE", (8.2, .6)), ("chaksu_to_refuge", "trained on\nChákṣu", (2.6, .17)),
                        ("riga_taught", "single-rater\nmodels", (1.0, 11))):
        ax.annotate(name, point(s, "cup"), xytext=at, fontsize=6.5, color=INK, ha="center", va="top", linespacing=1.05,
                    arrowprops=dict(arrowstyle="-", color=INK, lw=.5, shrinkA=1, shrinkB=2.5))
    ax.set(xscale="log", yscale="log", xlim=limits, ylim=limits, xlabel="Expected typical change (points)", ylabel="Actual typical change (points)")
    for axis in (ax.set_xticks, ax.set_yticks):
        axis([.1, 1, 10], ["0.1", "1", "10"])
    ax.minorticks_off()

    ax = right.subplots()
    blocks = [(t, block) for structures in d["model_change"]["settings"].values() for t, block in structures.items()] + [("tumor", d["tumor_change"])]
    for z, t in enumerate(("cup", "disc", "tumor", "lesion")):         # the many cups below the others
        rows = [row for key, block in blocks if key == t for row in block["size_mismatch"]["rows"] if abs(np.log(row["median_area_ratio"])) < LIMIT]
        mark(ax, *([row["size_by_median"][key] for row in rows] for key in ("expected_gain_pp", "gain_pp")), t, .5, zorder=3 + z,
             alpha=.6 if t == "cup" else 1)
    ax.plot([0, 9], [0, 9], color=OTHER, lw=.8, zorder=1)
    ax.text(6.35, 5.95, "actual = expected", fontsize=7, color=ink(RAW), rotation=45, rotation_mode="anchor", ha="left", va="top")
    ax.set(xlim=(-.4, 9), ylim=(-.4, 9), xlabel="Expected gain from resizing (points)", ylabel="Actual gain (points)")
    for axis in (ax.set_xticks, ax.set_yticks):
        axis([0, 2, 4, 6, 8])
    for sub, letter in ((left, "a"), (right, "b")):
        sub.text(.0, 1.0, letter, fontsize=PANEL, fontweight="bold", ha="left", va="top")
        sub.axes[0].set_box_aspect(1)
    return fig


def order_of_models(ax, block, version, raters, own):
    """Scores of all models under every rater, less their mean, with raters from small to large."""
    scores = block["changed_predictions"]["all"][version]["scores_pct"]
    table, colors = np.array([[scores[m][r] for r in raters] for m in own]), shades(own)
    for m, row, (marker, size) in zip(own, table - table.mean(axis=0), (("o", 3.8), ("v", 4.2), ("s", 3.6), ("D", 3.5), ("^", 4.2), ("P", 4.6))):
        ax.plot(range(len(raters)), row, color=colors[m], lw=1.3, marker=marker, ms=size, mec="white", mew=.5, zorder=3, label=ARCH[m])


def figure5(d):
    """Matching size and position settles the order of the models."""
    raters, own = by_size(sizes.reference_sizes(d, "refuge", "cup")), own_sizes(d, "refuge", "cup")
    fig = plt.figure(figsize=(.72 * WIDTH, 2.45))
    pair = fig.subplots(1, 2, sharey=True, width_ratios=[1.62, 1], gridspec_kw=dict(wspace=.03))
    for ax, version, title, letter in zip(pair, ("as_drawn", "rater_size_position"), ("Dice", "Matched Dice"), "ab"):
        order_of_models(ax, d["model_change"]["settings"]["refuge"]["cup"], version, raters, own)
        ax.plot([-.3, len(raters) - .7], [0, 0], color=LIGHT, lw=.7, zorder=0)      # ends before the names of the models
        ax.set_title(title, pad=3, x=.31 if version == "as_drawn" else .5)
        ax.set_xticks(range(len(raters)), raters)
        ax.set_xlim(-.4, len(raters) - .6)
        ax.text(-.2 if letter == "a" else -.06, 1.08, letter, transform=ax.transAxes, fontsize=PANEL, fontweight="bold", ha="left", va="top")
    pair[0].set_ylabel("Score minus the mean\nof all models (points)", labelpad=1)
    pair[0].set_xlim(-.4, len(raters) + 4.0)
    pair[0].set_ylim(bottom=-17)        # room for the lowest name above the axis
    fig.supxlabel("Rater who scores, from small to large cups", fontsize=8)
    label_line_ends(pair[0], [line for line in pair[0].lines if len(line.get_xdata()) == len(raters)])
    return fig


def figure6(d):
    """On the optic cup, one size factor from five outlined images gains more than a new model."""
    changes, tuned = d["model_change"]["settings"], d["fine_tuning"]["settings"]
    fig = plt.figure(figsize=(.66 * WIDTH, 2.75))
    ax = fig.subplots()
    gains = lambda block: block["resized_for_a_rater"]["groups"]["all"]["gain"]
    best = lambda block: gains(block)["best_model"]["all_images"]["mean_pp"]
    switched = lambda block: block["switching"]["all"]["models_of_other_raters_pp"]
    lesions, tumor = {key: changes[f"skin_{key}"]["lesion"] for key in SKIN}, d["tumor_change"]
    rows = {"Optic cup": [*((SETTINGS[s], best(changes[s]["cup"]), gains(changes[s]["cup"]), tuned.get(s)) for s in SETTINGS),
                          ("RIGA+, single-rater models", switched(d["taught_models"]["cup"]), gains(changes["riga_taught"]["cup"]), None)],
            "Skin lesions": [(SKIN[key], best(block), gains(block), None) for key, block in lesions.items()],
            "Pancreatic tumors": [("Single-rater models", switched(tumor), gains(tumor), None)]}
    y, names = 0, []
    ax.axvline(0, color=LIGHT, lw=.7, zorder=0)
    for heading, group in rows.items():
        names.append((y, heading))
        y += .95
        for name, other_model, gain, few_tuned in group:
            sized = gain["resized"]["few"]["5"]
            ax.plot(sized["ci95_pp"], [y, y], color=SIZE_POSITION, lw=1, zorder=2)
            ax.scatter(other_model, y, s=17, marker="D", color=RAW, lw=0, zorder=3)
            ax.scatter(sized["mean_pp"], y, s=22, color=SIZE_POSITION, edgecolor="white", lw=.6, zorder=4)
            if few_tuned is not None:
                few_tuned = few_tuned["fixed"]["all"]["fine_tuned"]
                ax.plot(few_tuned["ci95_pp"], [y, y], color=RAW, lw=.9, zorder=2)
                ax.scatter(few_tuned["mean_pp"], y, s=20, facecolor="white", edgecolor=RAW, lw=.9, zorder=3)
            names.append((y, name))
            y += 1
        y += .2
    ax.set(yticks=[at for at, _ in names], yticklabels=[name for _, name in names], ylim=(names[-1][0] + .7, -.6),
           xlabel="Mean gain in Dice (points)")
    for label in ax.get_yticklabels():
        if label.get_text() in rows:
            label.set_fontweight("bold")
    keys = [Line2D([], [], ls="", marker="D", ms=4.1, color=RAW, mew=0, label="Best model, chosen on all images"),
            Line2D([], [], ls="", marker="o", ms=4.7, color=SIZE_POSITION, mec="white", mew=.6, label="Resized with 5 images"),
            Line2D([], [], ls="", marker="o", ms=4.5, color="white", mec=RAW, mew=.9, label="Fine-tuned on 5 images")]
    ax.legend(handles=keys, loc="center right", bbox_to_anchor=(1.02, .52), handletextpad=.1, borderaxespad=.1, labelspacing=.35)
    ax.tick_params(axis="y", length=0)
    return fig


def write(results, folder):
    """Draw every figure whose data are there as a PDF and a PNG into ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    set_style()
    for number, draw in enumerate((figure1, figure2, figure3, figure4, figure5, figure6), 1):
        try:
            figure = draw(results)
        except FileNotFoundError as error:
            print(f"Figure {number} left out: {error}")
            continue
        figure.savefig(folder / f"figure{number}.pdf", metadata={"CreationDate": None})
        figure.savefig(folder / f"figure{number}.png", dpi=300)
        plt.close(figure)
