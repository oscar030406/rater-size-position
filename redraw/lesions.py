"""Redraw the outlines of many small lesions in three dimensions.

Volumes have the slice axis first. Distances are measured in millimeters within each slice, because raters outline lesions
slice by slice on thick slices. A mask is given as the flat places of its voxels in the volume.
"""

import numpy as np
from scipy import ndimage

from redraw.planar import dice_from_counts


# What a redraw takes from the other rater: the total volume, the volume of every shared lesion, also its center, also which
# lesions there are, or only which lesions there are.
METHODS = ("size", "lesion_size", "lesion_size_position", "lesion_all", "presence")
CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)
# Larger than any distance within a slice, so another slice never supplies the nearest voxel.
SLICE_GAP_MM = 1e4
TIE_SIGMA_MM = 2.0


def boundary_distance(mask, spacing):
    """Signed distance to the outline within a slice in mm, negative inside and infinite in empty slices."""
    sampling = (SLICE_GAP_MM, *spacing)
    inside = ndimage.distance_transform_edt(np.pad(mask, ((0, 0), (1, 1), (1, 1))), sampling)[:, 1:-1, 1:-1]
    outside = ndimage.distance_transform_edt(~mask, sampling)
    signed = np.round(np.where(mask, -inside, outside), 6)
    signed[~mask.any(axis=(1, 2))] = np.inf
    return signed


def growth_order(mask, spacing, limit, corner=(0, 0, 0), canvas=None):
    """Order voxels from the core of a mask outwards and return the first ``limit``.

    The mask is a block placed at ``corner`` of the canvas, and the result holds flat canvas places. A prefix of the
    order is the mask at that volume under one distance threshold. Voxels at equal distance, often a large part of a
    small lesion, are ranked by the local density of the mask, so any volume is reachable. ``spacing`` is that of the
    rows and columns.
    """
    canvas = mask.shape if canvas is None else canvas
    volume = int(np.count_nonzero(mask))
    if not volume or limit < 1:
        return np.empty(0, dtype=np.int64)
    slices = int(mask.any(axis=(1, 2)).sum())
    pad = 0
    if limit > volume:
        pad = int(np.ceil((np.sqrt(limit / slices) - np.sqrt(volume / slices)) / 2)) + 2
    size, corner = np.array(canvas[1:]), np.asarray(corner)
    while True:
        low = np.maximum(corner[1:] - pad, 0)
        high = np.minimum(corner[1:] + mask.shape[1:] + pad, size)
        block = np.zeros((len(mask), *(high - low)), dtype=bool)
        y, x = corner[1:] - low
        block[:, y:y + mask.shape[1], x:x + mask.shape[2]] = mask
        signed = boundary_distance(block, spacing)
        finite = signed[np.isfinite(signed)]
        count = min(limit, finite.size)
        cutoff = np.partition(finite, count - 1)[count - 1]
        # Every voxel left out of the block is at least pad + 1 voxels away.
        if cutoff < (pad + 1) * min(spacing) or np.array_equal(high - low, size):
            break
        pad *= 2
    density = ndimage.gaussian_filter(block.astype(float), (0, *(TIE_SIGMA_MM / np.array(spacing))), mode="constant")
    chosen = np.nonzero(signed <= cutoff)
    offset = (corner[0], *low)
    flat = np.ravel_multi_index(tuple(c + o for c, o in zip(chosen, offset)), canvas)
    # A multiplicative hash settles exact ties without favoring one side of the head.
    scattered = flat.astype(np.uint64) * np.uint64(2654435761) % np.uint64(2**32)
    order = np.lexsort((scattered, -np.round(density[chosen], 6), signed[chosen]))
    return flat[order[:count]]


def centroid(flat, canvas):
    return np.array([axis.mean() for axis in np.unravel_index(flat, canvas)])


def move_to(flat, target, canvas):
    """Move a mask by whole voxels to a centroid. Voxels that leave the canvas are lost."""
    step = np.rint(target - centroid(flat, canvas)).astype(int)
    moved = np.stack(np.unravel_index(flat, canvas)) + step[:, None]
    keep = ((moved >= 0) & (moved < np.array(canvas)[:, None])).all(axis=0)
    return np.ravel_multi_index(tuple(moved[:, keep]), canvas)


def ellipsoid(dims, volume):
    """Return a mask with the given volume that touches all faces of its box.

    The two conditions generally exclude an exact ellipsoid. Voxels are filled by
    increasing ellipsoidal radius after one central voxel on every face is set. If
    the volume cannot cover those, two opposite corners span the box instead.
    """
    dims = np.array(dims)
    out = np.zeros(dims, dtype=bool)
    for axis in range(3):
        for end in (0, dims[axis] - 1):
            at = (dims - 1) // 2
            at[axis] = end
            out[tuple(at)] = True
    if np.count_nonzero(out) > volume:
        out[:] = False
        out[0, 0, 0] = out[-1, -1, -1] = True
    radius = sum(((2 * np.arange(n) + 1) / n - 1).reshape(np.roll((n, 1, 1), axis)) ** 2
                 for axis, n in enumerate(dims))
    radius = np.where(out, np.inf, radius).ravel()
    out.ravel()[np.argsort(radius, kind="stable")[:volume - np.count_nonzero(out)]] = True
    return out


def lesion_groups(a, b):
    """Label the 26-connected groups of lesions in the union of two masks and count the voxels of both in each, as (group, mask)."""
    labels, count = ndimage.label(a | b, structure=CONNECTIVITY)
    return labels, np.stack([np.bincount(labels[mask], minlength=count + 1)[1:] for mask in (a, b)], axis=1)


def redraws(a, b, spacing):
    """Redraw mask ``a`` toward mask ``b`` by each of METHODS. Returns {method: flat places} and the sizes of lesion_groups.

    A lesion that only ``b`` has is drawn as an ellipsoid with the same volume and bounding box, which does not take over
    its outline.
    """
    canvas = a.shape
    labels, sizes = lesion_groups(a, b)
    pieces = {method: [np.empty(0, dtype=np.int64)] for method in METHODS[1:]}

    def add(piece, *methods):
        for method in methods:
            pieces[method].append(piece)

    for group, (box, (n_a, n_b)) in enumerate(zip(ndimage.find_objects(labels), sizes), 1):
        inside = labels[box] == group
        corner = np.array([s.start for s in box])
        on_canvas = lambda part: np.ravel_multi_index(tuple(np.stack(np.nonzero(part)) + corner[:, None]), canvas)
        part_a, part_b = (mask[box] & inside for mask in (a, b))
        if n_a and n_b:
            resized = growth_order(part_a, spacing, n_b, corner, canvas)
            add(resized, "lesion_size")
            add(move_to(resized, centroid(on_canvas(part_b), canvas), canvas), "lesion_size_position", "lesion_all")
            add(on_canvas(part_a), "presence")
        elif n_a:
            add(on_canvas(part_a), "lesion_size", "lesion_size_position")
        else:
            # The box of a group drawn by one rater is the box of that rater's lesion.
            add(on_canvas(ellipsoid(inside.shape, n_b)), "lesion_all", "presence")
    drawn = {method: np.unique(np.concatenate(parts)) for method, parts in pieces.items()}
    return {"size": growth_order(a, spacing, np.count_nonzero(b)), **drawn}, sizes


def dice(masks, areas, voxels):
    """Dice of flat (mask, voxel) masks, whose volumes are ``areas``, with a mask given by the places of its voxels."""
    return dice_from_counts(np.count_nonzero(masks[:, voxels], axis=1), areas + len(voxels))


def score_resized(prediction, references, spacing, factors, volumes):
    """Dice of an output that grows or shrinks by the distance to its outline.

    ``references`` is flat. Returns (reference, factor) scores at multiples of its own volume and (reference, volume)
    scores at given volumes. An empty output, or one that fills its slices, cannot reach a larger volume.
    """
    drawn = np.count_nonzero(references, axis=1)[:, None]
    wanted = np.concatenate((np.rint(np.count_nonzero(prediction) * factors), volumes)).astype(np.int64)
    order = growth_order(prediction, spacing, int(wanted.max()))
    hits = np.zeros((len(references), len(order) + 1), dtype=np.int64)
    np.cumsum(references[:, order], axis=1, out=hits[:, 1:])
    wanted = np.minimum(wanted, len(order))
    return np.split(dice_from_counts(hits[:, wanted], drawn + wanted), [len(factors)], axis=1)
