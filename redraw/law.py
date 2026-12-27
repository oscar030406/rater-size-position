"""Give predictions the size and position of a reference, and compare what this gains with what the law expects.

The law: Dice falls from its peak in proportion to the squared mismatch in size and position, with a steepness that
the mean Dice of the model fixes.
"""

import numpy as np
from scipy.sparse import csr_matrix

from redraw.levels import GRID, binned_counts, coefficient, level_cutoffs, size_order
from redraw.planar import dice_from_counts, interaction_rms, ordered_pairs, redraw, rescale


AS_DRAWN = int(np.flatnonzero(GRID == 0)[0])
# Cuts of the logits, ascending, so that an output shrinks along them. The middle one is a probability of one half.
CUTS = np.r_[-np.linspace(16, .25, 64), 0, np.linspace(.25, 16, 64)]
AT_HALF = int(np.flatnonzero(CUTS == 0)[0])
ROUNDING = 1e-9        # points by which equal scores can differ


# ---------- scores of one output after a change ----------

def dice(mask, reference):
    return dice_from_counts(float(np.count_nonzero(mask & reference)), np.count_nonzero(mask) + np.count_nonzero(reference))


def matched_dice(mask, reference):
    """Dice after a mask keeps its shape and takes the center and area of the reference. An empty mask stays empty."""
    return dice(redraw(mask, reference, "size_position") if mask.any() else mask, reference)


def matched_dice_in_proportion(mask, reference):
    """The same, but the mask is scaled in proportion instead of moving its outline by the same distance everywhere."""
    return dice(rescale(mask, reference), reference)


def size_levels(mask):
    """The first size of GRID at which each pixel belongs to an output, and the area at every size.

    A pixel that no size includes gets the length of the grid.
    """
    order = size_order(mask)
    if order is None:
        return np.full(mask.shape, len(GRID), dtype=np.uint8), np.zeros(len(GRID), dtype=np.int64)
    cutoffs, areas = level_cutoffs(order, mask.sum(), np.exp(GRID))
    return np.searchsorted(cutoffs, order).astype(np.uint8), areas


def dice_at_sizes(levels, areas, outline, step=(0, 0)):
    """Dice at every size of GRID, after the output moves by whole pixels.

    ``levels`` and ``areas`` come from size_levels, and ``outline`` holds the row and column of every pixel of the
    reference. Pixels that leave the image are lost.
    """
    (down, right), (height, width), sizes = step, levels.shape, len(areas)
    lost = np.ones(levels.shape, dtype=bool)
    lost[max(-down, 0):height - max(down, 0), max(-right, 0):width - max(right, 0)] = False
    rows, columns = outline[0] - down, outline[1] - right
    inside = (rows >= 0) & (rows < height) & (columns >= 0) & (columns < width)

    def up_to(values):
        return np.bincount(values, minlength=sizes + 1)[:sizes].cumsum()

    hits = up_to(levels[rows[inside], columns[inside]])
    return dice_from_counts(hits.astype(float), areas - up_to(levels[lost]) + len(outline[0]))


def dice_at_sizes_by_rank(values, mask, references, factors, areas=None):
    """Dice after an output takes ``factors`` times its area, likeliest pixels first, as (reference, factor).

    Everything is flat. ``values`` ranks the pixels, such as the logits of the model, and is -inf where no foreground
    can lie. ``mask`` is the output as it is. Its own pixels come before all others, so that a factor of one leaves it
    unchanged. If only some of the pixels with one value fit, their overlap counts in proportion, which is the mean
    over all orders. ``areas`` holds the areas of the references if the arrays leave out unlikely pixels.
    """
    possible = np.isfinite(values) | mask
    rank = np.where(possible, np.where(np.isfinite(values), values, 0), -np.inf).astype(np.float64)
    if possible.any():
        rank[mask] += np.ptp(rank[possible]) + 1
    wanted = np.clip(np.rint(np.count_nonzero(mask) * factors), 0, np.count_nonzero(possible)).astype(np.int64)
    totals, most = (references.sum(axis=1) if areas is None else areas)[:, None] + wanted, wanted.max(initial=0)
    if most == 0:
        return dice_from_counts(np.zeros(totals.shape), totals)
    top = np.flatnonzero(rank >= np.partition(rank, rank.size - most)[rank.size - most])
    top = top[np.argsort(-rank[top], kind="stable")]
    # Areas at which a group of equal values is complete.
    complete = np.r_[0, np.flatnonzero(np.diff(rank[top])) + 1, len(top)]
    hits = np.concatenate((np.zeros((len(references), 1)), references[:, top].cumsum(axis=1)), axis=1)[:, complete]
    return dice_from_counts(np.stack([np.interp(wanted, complete, row) for row in hits]), totals)


def dice_at_cuts(logits, references):
    """Dice of one output cut at every level of CUTS, as (reference, cut)."""
    flat = references.reshape(len(references), -1)
    everything = np.concatenate((flat, np.ones((1, flat.shape[1]), dtype=bool)))
    # A pixel is foreground for all cuts at or below its value.
    counts = binned_counts(everything, np.searchsorted(CUTS, logits.ravel(), side="right"), len(CUTS) + 1)
    kept = counts[:, ::-1].cumsum(axis=1)[:, ::-1][:, 1:]
    return dice_from_counts(kept[:-1].astype(float), flat.sum(axis=1)[:, None] + kept[-1])


def center(mask):
    """Mean row and column of the foreground, undefined for an empty mask."""
    rows, columns = np.nonzero(mask)
    return np.array([rows.mean(), columns.mean()]) if len(rows) else np.full(2, np.nan)


def common_step(offsets):
    """Mean of (..., image, axis) offsets in whole pixels, over the images where both masks have a center."""
    seen = np.isfinite(offsets).all(axis=-1, keepdims=True)
    return np.rint(np.where(seen, offsets, 0).sum(axis=-2) / np.maximum(seen.sum(axis=-2), 1)).astype(int)


# ---------- what the law expects ----------

def log_ratios(reference_areas, prediction_areas):
    """Log area of each rater over each run, as (image, rater, run), undefined if either is empty."""
    a, p = reference_areas[:, :, None].astype(float), prediction_areas[:, None].astype(float)
    return np.log(np.divide(a, p, out=np.full(np.broadcast_shapes(a.shape, p.shape), np.nan), where=(a > 0) & (p > 0)))


def median_without_gaps(values, axis=0):
    """Median along one axis without missing values, which is missing where all of them are."""
    ordered = np.sort(values, axis=axis)                                          # missing values go last
    count = np.isfinite(values).sum(axis=axis, keepdims=True)
    low, high = (np.take_along_axis(ordered, np.maximum(k, 0), axis) for k in ((count - 1) // 2, count // 2))
    return ((low + high) / 2).squeeze(axis)


def squared_radius(size, dimensions=2):
    """Squared radius of the disc of an area, or of the ball of a volume."""
    return size / np.pi if dimensions == 2 else (3 * size / (4 * np.pi))**(2 / 3)


def expected_gain(mean_dice, mismatch):
    """Points of Dice that outputs gain when their size, or size and position, come to suit a rater.

    The squared mismatch is the squared log ratio of the areas, plus the number of dimensions times the squared
    distance between the centers in units of the radius.
    """
    return coefficient(np.minimum(mean_dice, 1 - 1e-6)) / 2 * mismatch


def read_curves(curves, x):
    """Read (curve, size of GRID) curves at one log size each.

    A cubic through the four nearest grid points gives the values between them. The mean Dice is curved around its best
    size, and a straight line between two points would cut off up to 0.1 points of the peak where outputs score 95.
    Sizes outside the grid use its ends.
    """
    place = np.clip((x - GRID[0]) / (GRID[1] - GRID[0]), 0, len(GRID) - 1)
    first = np.clip(place.astype(int) - 1, 0, len(GRID) - 4)
    part = place - first
    weights = [np.prod([(part - j) / (k - j) for j in range(4) if j != k], axis=0) for k in range(4)]
    return sum(curves[np.arange(len(x)), first + k] * weight for k, weight in enumerate(weights))


# ---------- fitting one setting to the images that a rater outlined ----------

def nearest_first(settings, start):
    """Settings in the order of their distance from the one in use, so that argmax breaks ties toward it."""
    return np.argsort(np.abs(np.arange(settings) - start), kind="stable")


def model_mix(run_models, seeds):
    """Weights of the runs in every model's mean, as (replicate, model, run)."""
    mix = np.stack([seeds * (run_models == m) for m in np.unique(run_models)], axis=1).astype(np.float64)
    return mix / mix.sum(axis=2, keepdims=True)


def outlined_sums(flat, cases, order, sizes):
    """What the outlined images hold of the weighted sums over all images, for each number K of them.

    ``flat`` is (image, value), and ``cases`` and ``order`` are those of fitted_scores. An image counts with all the
    copies that a replicate has of it. Yields the (draw, value) sums and the (draw,) weights, with the draws of all
    replicates in one row.
    """
    rows = np.repeat(np.arange(len(cases)), order.shape[1])[:, None]
    for size in sizes:
        drawn = np.sort(order[..., :size].reshape(-1, size), axis=1)
        weights = cases[rows, drawn] * (np.diff(drawn, axis=1, prepend=-1) > 0)
        ends = np.arange(0, drawn.size + 1, size)
        picked = csr_matrix((weights.ravel().astype(flat.dtype), drawn.ravel(), ends), (len(drawn), len(flat)))
        yield picked @ flat, weights.sum(axis=1)


def fitted_scores(curves, start, run_models, cases, seeds, order, sizes, measured=None):
    """Mean scores when every run uses the setting with the highest mean Dice on the outlined images.

    A setting is the multiplier of an output's size or a cut of its logits. ``curves`` is (image, rater, run, setting)
    Dice, and ``start`` is the setting in use, to which ties stay closest. ``cases`` and ``seeds`` are replicate weights
    of images and runs, and ``order`` holds the (replicate, draw, position) images that a new rater outlines, of which
    the first K are used for every K in ``sizes``.

    Returns (replicate, model, rater) tables for the setting in use and for the best one on all images. Then follow
    (replicate, size, draw, model, rater) tables for the best setting on the first K images of each draw, and for the
    setting in use, both scored on the images that the draw does not outline. Another quantity of the same shape in
    ``measured`` is averaged in place of Dice, which still chooses the setting.
    """
    n, raters, runs, settings = curves.shape
    nearest = nearest_first(settings, start)
    flat, told = (None if table is None else table[..., nearest].astype(np.float32).reshape(n, -1) for table in (curves, measured))
    split = lambda sums: sums.reshape(len(cases), -1, raters, runs, settings)
    whole, weight = split(cases @ flat), cases.sum(axis=1)[:, None]
    best_on_all = whole.argmax(axis=-1)
    if told is None:
        told = flat
    else:
        whole = split(cases @ told)
    mix = model_mix(run_models, seeds)

    def read(best, gone=None, lost=0):
        """Mean at one setting per run, without what the outlined images hold of the sums.

        It is undefined if a draw outlines every image of a replicate.
        """
        at = lambda sums: np.take_along_axis(sums, best[..., None], axis=-1)[..., 0]
        sums = at(whole) if gone is None else at(whole) - at(gone)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.einsum("bmu,bdru->bdmr", mix, sums / (weight - lost)[..., None, None])

    few, few_native, total, done = [], [], 0, 0
    for size, (gone, lost) in zip(sizes, outlined_sums(told, cases, order, sizes)):
        added = order[..., done:size].reshape(-1, size - done)
        ends = np.arange(0, added.size + 1, size - done)
        total = total + csr_matrix((np.ones(added.size, np.float32), added.ravel(), ends), (len(added), n)) @ flat
        gone, lost = split(gone), lost.reshape(len(cases), -1)
        best = split(total).argmax(axis=-1)
        few.append(read(best, gone, lost))
        few_native.append(read(np.zeros_like(best), gone, lost))
        done = size
    return read(np.zeros_like(best_on_all))[:, 0], read(best_on_all)[:, 0], np.stack(few, axis=1), np.stack(few_native, axis=1)


# ---------- tables of models and raters ----------

def rank_agreement(tables):
    """Kendall's tau between the orders of models under two raters, averaged over rater pairs.

    ``tables`` has the final axes (model, rater). Ties count as zero.
    """
    n, k = tables.shape[-2:]
    i, j = np.triu_indices(n, k=1)
    a, b = np.triu_indices(k, k=1)
    sign = np.sign(tables[..., i, :] - tables[..., j, :])
    return (sign[..., a] * sign[..., b]).mean(axis=(-2, -1))


def gap_size(tables):
    """RMS gap between two models under one rater, over all model pairs and raters of (..., model, rater) tables."""
    n = tables.shape[-2]
    centered = tables - tables.mean(axis=-2, keepdims=True)
    return np.sqrt(2 * n / (n - 1) * np.mean(np.square(centered), axis=(-2, -1)))


def gap_change(tables):
    """RMS change of the gap between two models when the rater changes, over all pairs of both."""
    n, k = tables.shape[-2:]
    return interaction_rms(tables) * 2 * np.sqrt(n / (n - 1) * k / (k - 1))


def stretch_share(tables):
    """Percent of the squared changes of all gaps that comes from gaps growing or shrinking by one common factor.

    ``tables`` has the final axes (model, rater). With s the standard deviation of the models' scores under a rater, the
    squared change from a to b is (s_b - s_a)^2 plus a part that falls to zero when the scores under the two raters lie
    on a rising line. The first part alone never reverses the order of two models.
    """
    a, b = np.triu_indices(tables.shape[-1], k=1)
    centered = tables - tables.mean(axis=-2, keepdims=True)
    spread = np.sqrt(np.mean(np.square(centered), axis=-2))
    change = np.mean(np.square(centered[..., b] - centered[..., a]), axis=-2)
    return 100 * np.square(spread[..., b] - spread[..., a]).sum(axis=-1) / change.sum(axis=-1)


def losses_between_raters(tables, chosen_by=None):
    """Loss under one rater of the first place under another, as (..., rater pair).

    ``chosen_by`` holds other scores of the same models and raters that decide the first place.
    """
    a, b = ordered_pairs(tables.shape[-1]).T
    chosen = (tables if chosen_by is None else chosen_by).argmax(axis=-2)[..., None, a]
    return tables.max(axis=-2)[..., b] - np.take_along_axis(tables[..., b], chosen, axis=-2)[..., 0, :]


def left_after_swaps(native, swapped, pairs):
    """Percent of the change between raters that is left when one model of a pair borrows from the other.

    ``native`` is (..., rater, model) scores and ``swapped`` (..., rater, method, pair) scores of the first model of
    each ordered pair after it borrows from the second. The change is the RMS over pairs of models and of raters.
    """
    a, b = pairs.T

    def spread(x):
        # Over all pairs of raters, the mean squared difference is proportional to the variance.
        return np.sqrt(np.mean(np.square(x - x.mean(axis=0, keepdims=True)), axis=(0, -1)))

    target = np.moveaxis(native[..., b], -2, 0)
    whole = spread(target - np.moveaxis(native[..., a], -2, 0))
    return 100 * spread(target[..., None, :] - np.moveaxis(swapped, -3, 0)) / whole[..., None]


def own_and_others(table):
    """Mean score of models taught by the scoring rater, and of models taught by the others, for every rater.

    ``table`` has the final axes (teacher, architecture, rater), with teachers and raters in one order. The means are
    over architectures and over the other teachers.
    """
    by_teacher = table.mean(axis=-2)
    own = np.diagonal(by_teacher, axis1=-2, axis2=-1)
    return own, (by_teacher.sum(axis=-2) - own) / (table.shape[-1] - 1)
