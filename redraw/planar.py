"""Redraw 2-D masks with the size, position or shape of another, and score predictions against the redraws."""

from functools import cached_property
from itertools import permutations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates


# What a redraw takes from the other rater.
METHODS = ("size", "position", "size_position", "shape")
DENSITY_SIGMA = 2.0
LARGEST_SIDE = 1024


def ordered_pairs(n):
    """Return all ordered pairs of distinct indices, as a (pair, 2) array."""
    return np.array(list(permutations(range(n), 2)), dtype=int).reshape(-1, 2)


def elongation(masks):
    """How elongated the masks of a (..., height, width) stack are, as vectors of the plane.

    The length of a vector is the log ratio of the long to the short axis of the ellipse with the same second moments, and
    its direction has twice the angle between the long axis and the vertical. Elongations at right angles are therefore
    opposite and cancel in a mean. Undefined for an empty mask.
    """
    stack = masks.astype(np.float32)
    y, x = (np.arange(side, dtype=np.float64) - (side - 1) / 2 for side in masks.shape[-2:])
    rows, cols = (stack.sum(axis=axis, dtype=np.float64) for axis in (-1, -2))
    with np.errstate(divide="ignore", invalid="ignore"):
        count = rows.sum(axis=-1)
        down, right = rows @ y / count, cols @ x / count
        # A pixel is a unit square, which adds 1/12 to the variance along each axis.
        vertical, horizontal = rows @ y**2 / count - down**2 + 1 / 12, cols @ x**2 / count - right**2 + 1 / 12
        both = (stack @ x.astype(np.float32)).astype(np.float64) @ y / count - down * right
        vector = np.stack((vertical - horizontal, 2 * both), axis=-1) / (vertical + horizontal)[..., None]
        # This length is the hyperbolic tangent of the log ratio of the axes.
        length = np.linalg.norm(vector, axis=-1, keepdims=True)
        return vector * np.where(length > 0, np.arctanh(length) / length, np.where(np.isnan(length), np.nan, 1))


def box_of(mask):
    """Return the half-open bounding box in (top, bottom, left, right) order."""
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if not rows.size:
        return 0, 0, 0, 0
    return int(rows[0]), int(rows[-1] + 1), int(cols[0]), int(cols[-1] + 1)


def region(box):
    top, bottom, left, right = box
    return slice(top, bottom), slice(left, right)


def clip_box(box, shape):
    return tuple(np.clip(box, 0, np.repeat(shape, 2)))


def move_box(box, displacement):
    return tuple(box + np.repeat(displacement, 2))


def scatter(shape, corner):
    """Give every pixel its own whole number below LARGEST_SIDE squared, in no spatial order.

    The numbers depend only on the place relative to ``corner``.
    """
    row, column = ((np.arange(n) - start) % LARGEST_SIDE for n, start in zip(shape, corner))
    # Multiplying by an odd number permutes the places, so there are no ties.
    return (row[:, None] * LARGEST_SIDE + column) * 489905 % LARGEST_SIDE**2


def growth_order(mask, corner=(0, 0)):
    """Rank every pixel from the core of a mask outwards, with no two ranks equal.

    The mask at another area consists of the pixels with the lowest ranks. The whole
    part of a rank is the squared distance to the outline, negative inside, where
    pixels beyond the edge count as background. A ring of equal distance often holds
    several percent of the area, so its pixels are ranked by how much of their
    surroundings the mask fills, and exact ties are scattered. ``corner`` is the place
    in the array from which the scatter counts, usually that of the bounding box,
    so that a mask is ranked in the same way wherever it lies.
    """
    height, width = mask.shape
    if max(height, width) > LARGEST_SIDE:
        raise ValueError(f"masks can have at most {LARGEST_SIDE} pixels on a side")
    inside = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    signed = np.where(mask, -np.rint(inside**2), np.rint(distance_transform_edt(~mask)**2))
    density = gaussian_filter(mask.astype(np.float64), DENSITY_SIGMA, mode="constant")
    sparse = np.rint((1 - np.clip(density, 0, 1)) * (2**14 - 1))
    return signed + (sparse * LARGEST_SIDE**2 + scatter(mask.shape, corner)) / 2.0**34


def _centroid(box, pixels):
    y, x = np.nonzero(pixels)
    return np.array([y.mean() + box[0], x.mean() + box[2]])


class _Mask:
    """Foreground in its bounding rectangle, with reusable growth orders."""

    def __init__(self, pixels, box):
        self.pixels = pixels
        self.box = box
        self.area = int(pixels.sum())
        self.core = None
        self.around = None
        self.pad = 0

    @classmethod
    def from_array(cls, mask):
        box = box_of(mask)
        return cls(mask[region(box)], box)

    @cached_property
    def centroid(self):
        return _centroid(self.box, self.pixels)

    def moved(self, at, shape):
        """Place the foreground at a translated box and clip it to the canvas."""
        clipped = clip_box(at, shape)
        if clipped == at:
            return self, at
        patch = self.pixels[region(move_box(clipped, (-at[0], -at[2])))]
        cropped = _Mask.from_array(patch)
        return cropped, move_box(cropped.box, (clipped[0], clipped[2]))

    def resized(self, at, target, shape):
        """Keep as many of the first pixels in the growth order as the target area asks for."""
        target = int(np.clip(np.rint(target), 0, np.prod(shape)))
        if target == 0 or self.area == 0:
            return _EMPTY
        if target == self.area:
            return at, self.pixels
        if target < self.area:
            if self.core is None:
                self.core = growth_order(self.pixels)
            return at, self.core <= np.partition(self.core.ravel(), target - 1)[target - 1]

        pad = max(self.pad, int(np.ceil((np.sqrt(target) - np.sqrt(self.area)) / 2)) + 2)
        while True:
            field = tuple(at + np.array([-pad, pad, -pad, pad]))
            clipped = clip_box(field, shape)
            if max(self.pixels.shape) + 2 * pad > LARGEST_SIDE:
                # Rank only the pixels on the canvas. Their ranks are the same.
                corner = at[0] - clipped[0], at[2] - clipped[2]
                order = growth_order(np.pad(self.pixels, ((corner[0], clipped[1] - at[1]), (corner[1], clipped[3] - at[3]))), corner)
            else:
                if self.pad < pad:
                    self.around = growth_order(np.pad(self.pixels, pad), (pad, pad))
                    self.pad = pad
                order = self.around[region(move_box(clipped, (-field[0], -field[2])))]
            if order.size >= target:
                cutoff = np.partition(order.ravel(), target - 1)[target - 1]
                # A pixel outside the field is at least pad + 1 pixels from the foreground.
                if cutoff < (pad + 1)**2 or order.size == np.prod(shape):
                    return clipped, order <= cutoff
            # A field that reaches as far as the canvas is wide covers all of it.
            pad = min(2 * pad, max(shape))

    def rescaled(self, target, center, shape):
        """Scale the foreground in proportion about its centroid, which moves to ``center``.

        Every output pixel is traced back to its place in the original, where the signed
        distance to the outline is read by bilinear interpolation. The target number of
        pixels with the lowest distances is kept. Foreground beyond the canvas is lost,
        and the outline then moves outwards until the area on the canvas is the target.
        """
        if target == 0 or self.area == 0:
            return _EMPTY
        if target > np.prod(shape):
            raise ValueError("the target area is larger than the canvas")
        scale = np.sqrt(target / self.area)
        pad = 4
        while True:
            padded = np.pad(self.pixels, pad)
            # The outline runs halfway between a foreground pixel and its background neighbor.
            distance = np.where(padded, 0.5 - distance_transform_edt(padded), distance_transform_edt(~padded) - 0.5)
            first = np.array([self.box[0], self.box[2]]) - pad
            last = first + padded.shape - 1
            # Keep the output pixels whose places in the original lie in the padded rectangle.
            low = np.ceil(center + (first - self.centroid) * scale).astype(int)
            high = np.floor(center + (last - self.centroid) * scale).astype(int) + 1
            window = clip_box((low[0], high[0], low[1], high[1]), shape)
            places = [self.centroid[k] + (np.arange(window[2*k], window[2*k + 1]) - center[k]) / scale - first[k]
                      for k in (0, 1)]
            values = map_coordinates(distance, np.meshgrid(*places, indexing="ij"), order=1, mode="nearest")
            if values.size >= target:
                # Rounding keeps floating-point noise from deciding between equal distances.
                order = np.rint(values * 2**20) + scatter(
                    values.shape, np.floor(center).astype(int) - (window[0], window[2])) / LARGEST_SIDE**2
                cutoff = np.partition(order.ravel(), target - 1)[target - 1]
                # Interpolation outside the window uses pixels at least pad - 1 from the foreground.
                if cutoff < (pad - 1.5) * 2**20 or values.size == np.prod(shape):
                    return window, order <= cutoff
            pad *= 2


_EMPTY = ((0, 0, 0, 0), np.empty((0, 0), dtype=bool))


def _step(source, center):
    return np.rint(center - source.centroid).astype(int)


def _position(source, target, shape):
    if not source.area or not target.area:
        return source, source.box
    return source.moved(move_box(source.box, _step(source, target.centroid)), shape)


def _matched(source, place, area, shape):
    """Give the source an area and the center of ``place``, and keep its shape.

    It moves by whole pixels and then grows or shrinks. Growing and shrinking shift the
    center of an irregular outline, so it is moved further and drawn again for as long as
    this brings the center closer. An outline that loses pixels at the edge of the image
    may stop short of the center.
    """
    if not source.area or not place.area or not area:
        return _EMPTY
    closest, distance = _EMPTY, np.inf
    step = _step(source, place.centroid)
    while True:
        moved, at = source.moved(move_box(source.box, step), shape)
        if not moved.area:
            return closest
        drawn = moved.resized(at, area, shape)
        off = place.centroid - _centroid(*drawn)
        if np.hypot(*off) >= distance:
            return closest
        closest, distance = drawn, np.hypot(*off)
        step = step + np.rint(off).astype(int)


def rescale(source, target):
    """Give the source reference the target's area and center by scaling it in proportion.

    Unlike the redraws, which move the outline by the same distance everywhere,
    this keeps the ratios between all lengths, so notches and bulges stay.
    An empty source or target gives an empty mask.
    """
    source, target = np.asarray(source, dtype=bool), np.asarray(target, dtype=bool)
    if source.ndim != 2 or source.shape != target.shape:
        raise ValueError("source and target must be masks on the same 2-D canvas")
    out = np.zeros(source.shape, dtype=bool)
    if source.any() and target.any():
        b = _Mask.from_array(target)
        box, patch = _Mask.from_array(source).rescaled(b.area, b.centroid, source.shape)
        out[region(box)] = patch
    return out


def _redrawn(source, target, method, shape):
    if method == "size":
        return _matched(source, source, target.area, shape)
    if method == "position":
        moved, at = _position(source, target, shape)
        return at, moved.pixels
    if method == "size_position":
        return _matched(source, target, target.area, shape)
    if method == "shape":
        return _matched(target, source, source.area, shape)
    raise ValueError(f"unknown redraw method {method}")


def redraw(source, target, method):
    """Redraw the ``source`` mask with the size, position, both or shape of the ``target`` mask of the same image."""
    source, target = np.asarray(source, dtype=bool), np.asarray(target, dtype=bool)
    if source.ndim != 2 or source.shape != target.shape:
        raise ValueError("source and target must be masks on the same 2-D canvas")
    box, patch = _redrawn(_Mask.from_array(source), _Mask.from_array(target), method, source.shape)
    out = np.zeros(source.shape, dtype=bool)
    out[region(box)] = patch
    return out


def dice_from_counts(intersection, total):
    """Dice from foreground counts, with value one when both masks are empty."""
    return np.divide(2.0 * intersection, total,
                     out=np.ones_like(intersection, dtype=np.float32), where=total != 0)


def score_image(predictions, references, pairs):
    """Score the predictions of one image against the raters and against every redraw of one rater toward another.

    Returns run-by-rater Dice, run-by-method-by-pair Dice, the Dice of the first rater of every pair with the second,
    as drawn and after every redraw, the areas of the redraws, and those of the predictions.
    """
    shape = references.shape[1:]
    raters = [_Mask.from_array(mask) for mask in references]
    drawn = [_redrawn(raters[a], raters[b], method, shape) for method in METHODS for a, b in pairs]
    masks = [(rater.box, rater.pixels) for rater in raters] + drawn
    boxes = np.array([box for box, patch in masks if patch.size]).reshape(-1, 4)
    crop = (boxes[:, 0].min(), boxes[:, 1].max(), boxes[:, 2].min(), boxes[:, 3].max()) if len(boxes) else (0, 0, 0, 0)
    raster = np.zeros((len(masks), crop[1] - crop[0], crop[3] - crop[2]), dtype=np.float32)
    area = np.array([patch.sum() for _, patch in masks], dtype=np.int32)
    for layer, (box, patch) in zip(raster, masks):
        if patch.size:
            layer[region(move_box(box, (-crop[0], -crop[2])))] = patch
    flat = raster.reshape(len(raster), -1)
    n, runs = len(raters), len(predictions)
    scored = np.concatenate((predictions[(slice(None), *region(crop))].reshape(runs, -1).astype(np.float32), flat[:n]))
    overlap = scored @ flat.T
    predicted = predictions.sum(axis=(1, 2), dtype=np.int32)
    dice = dice_from_counts(overlap[:runs], predicted[:, None] + area)
    a, b = pairs.T
    columns = np.vstack((a, np.arange(n, len(masks)).reshape(len(METHODS), len(pairs))))
    agreement = dice_from_counts(overlap[runs + b, columns], area[b] + area[columns])
    return dice[:, :n], dice[:, n:].reshape(runs, len(METHODS), len(pairs)), agreement, area[n:].reshape(len(METHODS), -1), predicted


def disputed_pixels(agreement, areas, target_areas):
    """Count the pixels on which two references disagree, from their Dice and areas."""
    return np.rint((1 - agreement.astype(np.float64)) * (areas.astype(np.float64) + target_areas))


def random_correction(native, disputed, disputed_after, reference_areas, prediction_areas, pairs):
    """Expected Dice when a redraw's number of corrected pixels is picked at random.

    In each image, a random share of the pixels on which the two references
    disagree takes the destination rater's label, so that as many disputed
    pixels remain as after the redraw. Overlaps and areas are linear in this
    share. A redraw that adds disagreement counts as no correction.
    native is image by run by rater; the disputed counts are image by pair.
    """
    a, b = pairs.T
    left = np.divide(disputed_after, disputed, out=np.ones_like(disputed), where=disputed > 0)
    share = np.clip(1 - left, 0, 1)[:, None]
    predicted = prediction_areas[:, :, None].astype(np.float64)
    source, target = (reference_areas[:, None, r].astype(np.float64) for r in (a, b))
    overlap = ((1 - share) * native[:, :, a] * (predicted + source)
               + share * native[:, :, b] * (predicted + target)) / 2
    return dice_from_counts(overlap, predicted + (1 - share) * source + share * target)


def random_draws(predictions, source, target, switched, draws, rng):
    """Dice of every prediction with ``source`` after some of its pixels took the label of ``target``, as (draw, prediction).

    Every draw picks ``switched`` pixels at random among those on which the two references disagree.
    random_correction gives the Dice at the average overlap and area over all such draws.
    """
    where = np.flatnonzero(source != target)
    added = np.where(target.ravel()[where], np.float32(1), np.float32(-1))
    changes = np.zeros((draws, len(where)), dtype=np.float32)
    if switched:
        picked = rng.random(changes.shape, dtype=np.float32).argpartition(switched - 1, axis=1)[:, :switched]
        np.put_along_axis(changes, picked, added[picked], axis=1)
    flat = predictions.reshape(len(predictions), -1)
    overlap = np.count_nonzero(flat[:, source.ravel()], axis=1) + changes @ flat[:, where].T.astype(np.float32)
    area = np.count_nonzero(source) + changes.sum(axis=1, dtype=np.float64)
    return dice_from_counts(overlap.astype(np.float64), area[:, None] + np.count_nonzero(flat, axis=1))


def rms(values, axis=None):
    return np.sqrt(np.mean(np.square(values), axis=axis))


def share_pct(whole, part):
    """Share of the squared changes ``whole`` that the changes ``part`` reproduce, in percent."""
    total = np.sum(whole**2)
    return float(100 * (1 - np.sum((whole - part)**2) / total)) if total else None


def interaction_rms(table):
    """RMS of the interaction in a table with final axes model and rater."""
    centered = (table - table.mean(axis=-1, keepdims=True) - table.mean(axis=-2, keepdims=True)
                + table.mean(axis=(-2, -1), keepdims=True))
    return rms(centered, axis=(-2, -1))


def weighted_tables(scores, run_models, cases, seeds):
    """Average image-by-run scores using shared image counts and within-model seed counts."""
    n_rep = len(cases)
    flat = scores.reshape(*scores.shape[:2], -1)
    image_means = (cases / cases.sum(axis=1, keepdims=True)) @ flat.reshape(len(scores), -1)
    image_means = image_means.reshape(n_rep, flat.shape[1], flat.shape[2])
    tables = []
    for model in np.unique(run_models):
        keep = run_models == model
        weights = seeds[:, keep]
        weights = weights / weights.sum(axis=1, keepdims=True)
        tables.append(np.einsum("br,brs->bs", weights, image_means[:, keep]))
    return np.stack(tables, axis=1).reshape(n_rep, len(tables), *scores.shape[2:])


def dice_table(predictions, references):
    """Dice of every prediction with every reference of one image, as (prediction, reference), from stacks of masks."""
    p, r = (np.asarray(masks).reshape(len(masks), -1).astype(np.float32) for masks in (predictions, references))
    return dice_from_counts(p @ r.T, p.sum(axis=1)[:, None] + r.sum(axis=1))


def redraw_pairs(references, pairs):
    """The first rater of every pair with the size and position of the second, as (pair, height, width).

    The same as redraw() pair by pair, but every outline is ranked only once.
    """
    raters = [_Mask.from_array(mask) for mask in references]
    out = np.zeros((len(pairs), *references.shape[1:]), dtype=bool)
    for mask, (a, b) in zip(out, pairs):
        box, patch = _redrawn(raters[a], raters[b], "size_position", references.shape[1:])
        mask[region(box)] = patch
    return out


def move_and_resize(mask, step, factor):
    """Move a mask by whole pixels, then grow or shrink it until its area on the canvas is ``factor`` times the original one."""
    source = _Mask.from_array(mask)
    moved, at = source.moved(move_box(source.box, step), mask.shape)
    box, patch = moved.resized(at, source.area * factor, mask.shape)
    out = np.zeros(mask.shape, dtype=bool)
    out[region(box)] = patch
    return out
