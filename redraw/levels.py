"""Score predictions while a reference grows and shrinks, and count the pixels that a new reference contests between two models."""

import numpy as np

from redraw.planar import box_of, dice_from_counts, growth_order, interaction_rms, redraw


# Log factors between the areas at which references are drawn.
GRID = np.arange(-32, 33) * 0.05
# A change of rater split in two: to the size and position of the new outline, then to its shape.
STEPS = ("size_position", "shape")


def log_area(area):
    """The log area, where an empty mask counts as one pixel."""
    return np.log(np.maximum(area, 1))


def size_order(mask):
    """The rank of every pixel in the order in which the mask grows, or None for an empty mask."""
    return growth_order(mask, box_of(mask)[::2]) if mask.any() else None


def level_cutoffs(order, area, factors):
    """The highest rank and the number of pixels of a mask at every factor of its area.

    Where no pixel is left, the highest rank is minus infinity.
    """
    ranked = np.sort(order, axis=None)
    target = np.clip(np.rint(area * factors), 0, ranked.size).astype(int)
    return np.where(target > 0, ranked[np.maximum(target, 1) - 1], -np.inf), target


def binned_counts(masks, labels, bins):
    """Count the foreground of flat masks among the pixels with each label, as (mask, label)."""
    order = np.argsort(labels, kind="stable")
    sizes = np.bincount(labels, minlength=bins)
    used = np.flatnonzero(sizes)
    out = np.zeros((len(masks), bins), dtype=np.int64)
    if used.size:
        starts = (np.cumsum(sizes) - sizes)[used]
        out[:, used] = np.add.reduceat(masks[:, order].view(np.uint8), starts, axis=1, dtype=np.int64)
    return out


def score_levels(predictions, references, factors):
    """Dice of the predictions of one image with every reference at several areas.

    ``factors`` is (reference, level), in units of the area of the reference as drawn. Returns the Dice as
    (prediction, reference, level) and the areas that the references reach, which are whole pixels.
    """
    flat = predictions.reshape(len(predictions), -1)
    areas = np.count_nonzero(flat, axis=1)
    pixels = np.flatnonzero(flat.any(axis=0))
    flat = flat[:, pixels]
    dice = np.empty((len(flat), *factors.shape), dtype=np.float32)
    reached = np.zeros(factors.shape, dtype=np.int32)
    for r, mask in enumerate(references):
        order, hits = size_order(mask), np.zeros((len(flat), factors.shape[1]))
        if order is not None:
            cutoffs, reached[r] = level_cutoffs(order, np.count_nonzero(mask), factors[r])
            levels, place = np.unique(cutoffs, return_inverse=True)
            # A pixel enters at the first cutoff that is not below its rank.
            labels = np.searchsorted(levels, order.ravel()[pixels], side="left")
            hits = binned_counts(flat, labels, len(levels) + 1).cumsum(axis=1)[:, place].astype(float)
        dice[:, r] = dice_from_counts(hits, areas[:, None] + reached[r])
    return dice, reached


def first_places(table, x):
    """The model with the highest score at every level of a (model, level) table, and where first place passes on.

    ``x`` is the log size of the reference at every level. Returns the winner at every level, the last levels before
    the changes, and the log sizes at which the scores of the old and the new winner cross, by linear interpolation.
    """
    winner = table.argmax(axis=0)
    last = np.flatnonzero(np.diff(winner))
    old, new = winner[last], winner[last + 1]
    before = table[old, last] - table[new, last]
    after = table[new, last + 1] - table[old, last + 1]
    return winner, last, x[last] + (x[last + 1] - x[last]) * before / (before + after)


def contested_pixels(predictions, references, pairs):
    """Count the pixels that a change of rater contests between two models.

    These are the pixels that only one of the two models marks and whose label changes. ``predictions`` is (seed, model,
    height, width) and ``pairs`` holds the old and the new rater. Returns the pixels in favor of the first model minus those
    in favor of the second, and all of them, both as (seed, model pair, step, rater pair).
    """
    seeds, models = predictions.shape[:2]
    flat = predictions.reshape(seeds, models, -1)
    refs = references.reshape(len(references), -1).astype(np.int8)
    middle = np.stack([redraw(references[a], references[b], "size_position").ravel() for a, b in pairs]).astype(np.int8)
    a, b = pairs.T
    changed = np.stack((middle - refs[a], refs[b] - middle))
    pixels = np.flatnonzero(changed.any(axis=(0, 1)) & flat.any(axis=(0, 1)) & ~flat.all(axis=(0, 1)))
    changed = changed[..., pixels].reshape(-1, len(pixels)).astype(np.float32)
    flat = flat[..., pixels].astype(np.float32)
    i, j = np.triu_indices(models, k=1)
    apart = (flat[:, i] - flat[:, j]).reshape(-1, len(pixels))
    shape = seeds, len(i), len(STEPS), len(pairs)
    return (apart @ changed.T).reshape(shape), (np.abs(apart) @ np.abs(changed).T).reshape(shape)


def others_vote(masks):
    """For every rater, the pixels that at least half of the other raters mark, from (rater, ...) masks."""
    votes = masks.sum(axis=0, dtype=np.int16) - masks
    return 2 * votes >= len(masks) - 1


def coefficient(mean_dice):
    """Points by which the gap between two models changes per product of two differences in log size."""
    return 100 / (2 * np.pi * (1 - mean_dice))


def size_product(table, model_sizes, rater_sizes):
    """Expected and actual typical change of the gaps between models when the rater changes.

    ``table`` is the mean Dice between 0 and 1 as (model, rater), and the sizes are areas or volumes in one unit. A
    spread is the root mean square difference of two log sizes, and a change that of two gaps, over all pairs.
    """
    # A root mean square over pairs exceeds that of the deviations from the mean by these factors.
    of_models, of_raters = (np.sqrt(2 * n / (n - 1)) for n in table.shape)
    model_spread = np.log(model_sizes).std() * of_models
    rater_spread = np.log(rater_sizes).std() * of_raters
    c0 = coefficient(table.mean())
    expected = c0 * model_spread * rater_spread
    actual = 100 * interaction_rms(table) * of_models * of_raters
    return {name: float(value) for name, value in (
        ("model_spread", model_spread), ("rater_spread", rater_spread), ("c0_pp", c0),
        ("expected_rms_pp", expected), ("actual_rms_pp", actual), ("actual_over_expected", actual / expected))}
