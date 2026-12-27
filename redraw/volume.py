"""Redraw the outline of one solid target in three dimensions, with the volume of cubic voxels in place of the area of pixels.

The rules are those of planar, and masks of images are redrawn in the same way as long as they stay clear of the edge. A
patient continues beyond the window that the models see, so a redrawn outline may reach beyond it. What lies outside counts
towards the volume of the outline and overlaps with nothing.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from redraw.law import median_without_gaps
from redraw.planar import DENSITY_SIGMA, dice_from_counts


SIDE_BITS = {2: 10, 3: 9}          # every voxel of a block with sides below 2 to this power has its own number
DENSITY_BITS = 14
DISTANCE_BITS = 20                 # interpolated distances are rounded to this many binary places


def scatter(shape, corner):
    """Give every voxel of a block its own whole number, in no spatial order. The numbers depend only on the place relative to ``corner``."""
    bits, dimensions = SIDE_BITS[len(shape)], len(shape)
    place = np.zeros((1,) * dimensions, dtype=np.int64)
    for axis, (size, start) in enumerate(zip(shape, corner)):
        along = (np.arange(size) - start) % 2**bits
        place = place * 2**bits + along.reshape([-1 if k == axis else 1 for k in range(dimensions)])
    # Multiplying by an odd number permutes the places, so that no direction is favored.
    return place * 489905 % 2**(bits * dimensions)


def growth_ranks(block, corner):
    """Rank the voxels of a block from the core of the mask in it outwards, as whole numbers without ties.

    The leading part of a rank is the squared distance to the outline, negative inside, where voxels
    beyond the block count as background. Voxels at equal distance are ranked by how much of their
    surroundings the mask fills, and exact ties are scattered by the place relative to ``corner``.
    """
    inside = distance_transform_edt(np.pad(block, 1))[(slice(1, -1),) * block.ndim]
    signed = np.where(block, -np.rint(inside**2), np.rint(distance_transform_edt(~block)**2)).astype(np.int64)
    density = gaussian_filter(block.astype(np.float64), DENSITY_SIGMA, mode="constant")
    sparse = np.rint((1 - np.clip(density, 0, 1)) * (2**DENSITY_BITS - 1)).astype(np.int64)
    return (signed * 2**DENSITY_BITS + sparse) * 2**(SIDE_BITS[block.ndim] * block.ndim) + scatter(block.shape, corner)


class Outline:
    """The foreground of a mask, which can be redrawn at another volume and place."""

    def __init__(self, mask):
        places = np.nonzero(mask)
        self.window = np.array(mask.shape)
        self.volume = len(places[0])
        self.center = np.full(mask.ndim, np.nan)
        self.order = np.empty((0, mask.ndim), dtype=np.int32)
        if self.volume:
            self.corner = np.array([axis.min() for axis in places])
            self.center = np.array([axis.mean() for axis in places])
            self.block = mask[tuple(slice(axis.min(), axis.max() + 1) for axis in places)]

    def first(self, count):
        """The first ``count`` voxels in the order in which the outline grows from its core, as places relative to its corner."""
        if count > len(self.order):
            dimensions = self.block.ndim
            pad = 0
            if count > self.volume:
                pad = int(np.ceil((count**(1 / dimensions) - self.volume**(1 / dimensions)) / 2)) + 2
            while True:
                block = np.pad(self.block, pad)
                ranks = growth_ranks(block, (pad,) * dimensions).ravel()
                if len(ranks) >= count:
                    last = np.partition(ranks, count - 1)[count - 1]
                    # A voxel outside the block is at least pad + 1 voxels from the mask.
                    if count <= self.volume or last >> (DENSITY_BITS + SIDE_BITS[dimensions] * dimensions) < (pad + 1)**2:
                        break
                pad = 2 * pad + 1
            chosen = np.flatnonzero(ranks <= last)
            chosen = chosen[np.argsort(ranks[chosen])]
            self.order = np.stack(np.unravel_index(chosen, block.shape), axis=1).astype(np.int32) - pad
        return self.order[:count]

    def placed(self, count, step=0):
        """The outline at a volume of ``count`` voxels, moved by whole voxels.

        Returns the flat places in the window of the voxels that lie in it, and which voxels of the growth order these are.
        """
        at = self.first(count) + (self.corner + step).astype(np.int32)
        within = ((at >= 0) & (at < self.window)).all(axis=1)
        return np.ravel_multi_index(tuple(at[within].T), self.window), within

    def scaled(self, count, center):
        """Flat places in the window of the outline scaled in proportion to ``count`` voxels about its center, which moves to ``center``.

        Every voxel is traced back to its place in the original, where the signed distance to the outline is
        read by linear interpolation. The voxels with the lowest distances are kept, and those outside the
        window left out.
        """
        dimensions = self.block.ndim
        scale, bits = (count / self.volume)**(1 / dimensions), SIDE_BITS[dimensions] * dimensions
        pad = 4
        while True:
            padded = np.pad(self.block, pad)
            # The outline runs halfway between a voxel of the mask and its neighbor outside.
            distance = np.where(padded, .5 - distance_transform_edt(padded), distance_transform_edt(~padded) - .5)
            first = self.corner - pad
            low = np.ceil(center + (first - self.center) * scale).astype(int)
            high = np.floor(center + (first + padded.shape - 1 - self.center) * scale).astype(int) + 1
            back = [(np.arange(start, stop) - at) / scale + from_ - corner
                    for start, stop, at, from_, corner in zip(low, high, center, self.center, first)]
            values = map_coordinates(distance, np.meshgrid(*back, indexing="ij"), order=1, mode="nearest")
            if values.size >= count:
                # Rounding keeps floating-point noise from deciding between equal distances.
                order = np.rint(values * 2**DISTANCE_BITS).astype(np.int64) * 2**bits + scatter(values.shape, np.floor(center).astype(int) - low)
                last = np.partition(order, count - 1, axis=None)[count - 1]
                # Voxels beyond the block come from places at least pad - 1 from the mask.
                if last >> bits < (pad - 1.5) * 2**DISTANCE_BITS:
                    at = np.stack(np.nonzero(order <= last)) + low[:, None]
                    within = ((at >= 0) & (at < self.window[:, None])).all(axis=0)
                    return np.ravel_multi_index(tuple(at[:, within]), self.window)
            pad *= 2


NOWHERE = np.empty(0, dtype=np.int64), 0


def matched(source, target):
    """Give an outline the volume and center of another one and keep its shape.

    Growing and shrinking shift the center of an irregular outline, so the step that follows takes
    this into account. Returns flat places in the window, and the volume with what lies outside.
    """
    if not source.volume or not target.volume:
        return NOWHERE
    step = np.rint(target.center - source.corner - source.first(target.volume).mean(axis=0)).astype(int)
    return source.placed(target.volume, step)[0], target.volume


def rescaled(source, target):
    """Like ``matched``, but scale the outline in proportion about its center, so that its notches and bulges scale too."""
    if not source.volume or not target.volume:
        return NOWHERE
    return source.scaled(target.volume, target.center), target.volume


def changed(source, factor, step):
    """Multiply the volume of an outline and move it by whole voxels. Returns the same as ``matched``."""
    volume = int(np.rint(source.volume * factor))
    return (source.placed(volume, step)[0], volume) if volume else NOWHERE


def typical_step(offsets):
    """Median of (case, ..., axis) offsets in whole voxels, over the cases where both masks have a center."""
    return np.rint(np.nan_to_num(median_without_gaps(offsets))).astype(int)


def typical_change(volumes, centers, pairs):
    """The volume factor and the step in whole voxels that turn one rater into another in the typical case, for every ordered pair.

    Both are medians over the cases in which both outlines have a volume. Tumor volumes span three orders of
    magnitude, so that two patients can make up half of a total, and an outline that lies elsewhere pulls a mean
    position along. ``volumes`` is (case, rater) and ``centers`` (case, rater, axis), undefined where an outline is empty.
    """
    a, b = pairs.T
    logs = np.log(np.where(volumes > 0, volumes, np.nan))
    return np.exp(median_without_gaps(logs[:, b] - logs[:, a])), typical_step(centers[:, b] - centers[:, a])


def dice(masks, redrawn):
    """Dice of flat (mask, voxel) masks with a redrawn outline, given by its places in the window and its volume."""
    where, volume = redrawn
    return dice_from_counts(np.count_nonzero(masks[:, where], axis=1).astype(np.float64), np.count_nonzero(masks, axis=1) + volume)


def dice_at_volumes(outline, masks, factors, step=0):
    """Dice of flat masks with an outline that grows or shrinks to every factor of its volume and then moves, as (mask, factor)."""
    drawn = np.count_nonzero(masks, axis=1)[:, None]
    if not outline.volume:
        return np.repeat(dice_from_counts(np.zeros_like(drawn, dtype=np.float64), drawn), len(factors), axis=1)
    counts = np.rint(outline.volume * factors).astype(int)
    where, within = outline.placed(counts.max(), step)
    hits = np.zeros((len(masks), counts.max() + 1), dtype=np.int64)
    hits[:, 1:][:, within] = masks[:, where]
    return dice_from_counts(np.cumsum(hits, axis=1)[:, counts].astype(np.float64), counts + drawn)


def ball_dice(mask, beyond=False):
    """Dice of a mask with the ball, in an image the circle, that has its center and as many voxels.

    ``beyond`` lets the ball reach outside the window, as the redrawn outlines do.
    """
    places = np.nonzero(mask)
    count = len(places[0])
    if not count:
        return np.nan
    middle = np.array([axis.mean() for axis in places])
    reach = 2 + ((count / np.pi)**(1 / 2) if mask.ndim == 2 else (.75 * count / np.pi)**(1 / 3))
    low, high = np.floor(middle - reach).astype(int), np.ceil(middle + reach).astype(int) + 1
    if not beyond:
        low, high = np.zeros(mask.ndim, dtype=int), np.array(mask.shape)
    axes = np.ogrid[tuple(slice(a, b) for a, b in zip(low, high))]
    distance = sum((axis - at)**2 for axis, at in zip(axes, middle))
    nearest = np.stack(np.unravel_index(np.argpartition(distance, count - 1, axis=None)[:count], distance.shape)) + low[:, None]
    nearest = nearest[:, ((nearest >= 0) & (nearest < np.array(mask.shape)[:, None])).all(axis=0)]
    return float(mask[tuple(nearest)].sum() / count)
