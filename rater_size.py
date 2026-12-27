"""Measure how large segmentation models draw next to a rater, and resize their masks to that rater.

python rater_size.py report --models models --reference rater
python rater_size.py resize --masks models/unet --factor 1.2 --out unet_resized
"""
import argparse
import csv
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

SUFFIXES = (".nii.gz", ".nii", ".png", ".tif", ".tiff", ".bmp", ".npy")
# Area factors that are tried, ordered from no change outwards, so that the factor closest to 1 wins a tie.
FACTORS = np.exp(sorted(np.arange(-32, 33) * .05, key=abs))
COLUMNS = ("model", "images", "dice", "matched_dice", "relative_size", "empty_pct", "factor", "dice_resized", "expected_gain")


def list_masks(folder):
    """The masks of a folder by file name without extension."""
    names = {}
    for path in sorted(p for p in folder.iterdir() if p.name.lower().endswith(SUFFIXES)):
        suffix = next(s for s in SUFFIXES if path.name.lower().endswith(s))
        names[path.name[:-len(suffix)]] = path
    if not names:
        sys.exit(f"{folder} holds no masks ({', '.join(SUFFIXES)}).")
    return names


def read(path):
    """The values of a mask, the size of a pixel or voxel along every axis, and for NIfTI the image that holds them."""
    if ".nii" in path.suffixes:
        import nibabel
        image = nibabel.load(path)
        values = np.asarray(image.dataobj)
        spacing = tuple(map(float, image.header.get_zooms()[:values.ndim]))
    else:
        image, values = None, np.load(path) if path.suffix == ".npy" else np.asarray(Image.open(path))
        spacing = (1.,) * values.ndim
    if values.ndim not in ((2, 3) if image else (2,)):
        sys.exit(f"{path} has shape {values.shape}. Masks need one channel, and 3-D masks need to be NIfTI files, which hold the voxel size.")
    if (values != np.rint(values)).any():
        sys.exit(f"{path} holds fractions, which look like probabilities. Save a mask instead.")
    return values, spacing, image


def write(path, mask, values, image, label):
    """Save a mask with the file type, data type and foreground value of the one that it comes from."""
    new = (mask * values.dtype.type(label or values.max())).astype(values.dtype)
    if image is not None:
        import nibabel
        nibabel.save(type(image)(new, image.affine, image.header), path)
    elif path.suffix == ".npy":
        np.save(path, new)
    else:
        Image.fromarray(new).save(path)


def foreground(values, label):
    return values == label if label else values != 0


def growth_order(mask, spacing, largest):
    """Rank the pixels of a non-empty mask from its core outwards.

    Returns a box and ranks. The mask at an area of n pixels, for n up to ``largest``, is ``ranks < n`` inside the box and empty
    outside. Pixels are ranked by distance to the outline, at equal distance by how much of their surroundings the mask fills, and
    what is still equal is scattered.
    """
    places = np.nonzero(mask)
    margin = (largest * np.prod(spacing))**(1 / mask.ndim)
    while True:
        extra = [int(np.ceil(margin / step)) for step in spacing]
        box = tuple(slice(max(at.min() - more, 0), at.max() + more + 1) for at, more in zip(places, extra))
        part = mask[box]
        inside = distance_transform_edt(np.pad(part, 1), sampling=spacing)[(slice(1, -1),) * mask.ndim]
        square = np.round(np.where(part, -inside**2, distance_transform_edt(~part, sampling=spacing)**2), 6)
        # Every pixel closer than the margin lies in the box.
        if part.shape == mask.shape or part.size >= largest and np.partition(square, largest - 1, axis=None)[largest - 1] < margin**2:
            break
        margin *= 2
    filled = np.round(gaussian_filter(part.astype(float), 2 / np.asarray(spacing), mode="constant"), 4)
    scattered = np.random.default_rng(0).permutation(part.size)
    order = np.lexsort((scattered, -filled.ravel(), square.ravel()))
    ranks = np.empty(part.size, dtype=np.int64)
    ranks[order] = np.arange(part.size)
    return box, ranks.reshape(part.shape)


def resized(mask, spacing, area):
    """The mask with its outline moved in or out by the same distance everywhere until it has ``area`` pixels."""
    out, area = np.zeros_like(mask), min(int(np.rint(area)), mask.size)
    if mask.any() and area:
        box, ranks = growth_order(mask, spacing, area)
        out[box] = ranks < area
    return out


def center(mask):
    return np.array([at.mean() for at in np.nonzero(mask)])


def moved(mask, step):
    """The mask after a step of whole pixels. What leaves the image is lost."""
    out = np.zeros_like(mask)
    at = np.array(np.nonzero(mask)) + np.asarray(step)[:, None]
    out[tuple(at[:, ((at >= 0) & (at < np.array(mask.shape)[:, None])).all(axis=0)])] = True
    return out


def matched(mask, target, spacing):
    """The mask at the area and the center of a target.

    Resizing shifts the center of an irregular mask, so a second step makes up for this.
    """
    first = resized(mask, spacing, target.sum())
    if not first.any():
        return first
    return resized(moved(mask, np.rint(center(target) - center(first)).astype(int)), spacing, target.sum())


def dice(a, b):
    total = a.sum() + b.sum()
    return 2 * (a & b).sum() / total if total else 1.


def dice_by_factor(mask, target, spacing):
    """Dice with the target of the mask at every one of FACTORS."""
    if not mask.any():
        return np.full(len(FACTORS), float(not target.any()))
    areas = np.clip(np.rint(mask.sum() * FACTORS), 0, mask.size).astype(int)
    box, ranks = growth_order(mask, spacing, areas.max())
    hits = np.sort(ranks[target[box]])
    return 2 * np.searchsorted(hits, areas) / (areas + target.sum())


def report(models, reference, label=None):
    """One row for every folder of masks in ``models``, scored on the images that the reference has."""
    folders = sorted(p for p in models.iterdir() if p.is_dir())
    if not folders:
        sys.exit(f"{models} needs one folder of masks per model.")
    rows, targets = [], list_masks(reference)
    for folder in folders:
        masks = list_masks(folder)
        if missing := sorted(targets.keys() - masks.keys()):
            sys.exit(f"{folder} lacks {len(missing)} images of the reference, such as {missing[0]}. If the model found nothing, add an empty mask.")
        found = []
        for name, path in targets.items():
            (values, spacing, _), (drawn, _, _) = read(path), read(masks[name])
            if values.shape != drawn.shape:
                sys.exit(f"{masks[name]} has shape {drawn.shape}, but {path} has {values.shape}.")
            target, mask = foreground(values, label), foreground(drawn, label)
            found.append((mask.sum(), target.sum(), dice(mask, target), dice(matched(mask, target, spacing), target) if target.any() else math.nan,
                          dice_by_factor(mask, target, spacing)))
        area, wanted, plain, alike, curves = (np.array(column) for column in zip(*found))
        both = (area > 0) & (wanted > 0)
        if not both.any():
            sys.exit(f"{folder} and the reference never both hold a target in the same image.")
        curve = curves.mean(axis=0)
        # Dice falls from its peak with the square of the log ratio of the areas, and faster where it is high.
        gain = np.log(np.median(wanted[both] / area[both]))**2 / (4 * math.pi * max(1 - plain.mean(), 1e-6))
        rows.append((folder.name, len(area), 100 * plain.mean(), 100 * np.nanmean(alike), area.sum() / wanted.sum(), 100 * (area == 0).mean(),
                     FACTORS[curve.argmax()], 100 * curve.max(), 100 * gain))
    return rows


def resize(masks, factor, out, label=None):
    """Write every mask of a folder at ``factor`` times its area, or volume."""
    if out.resolve() == masks.resolve():
        sys.exit("Choose another folder for the new masks.")
    out.mkdir(parents=True, exist_ok=True)
    for path in list_masks(masks).values():
        values, spacing, image = read(path)
        mask = foreground(values, label)
        if len(np.unique(values[mask])) > 1:
            sys.exit(f"{path} holds several labels. Pick one with --label.")
        write(out / path.name, resized(mask, spacing, mask.sum() * factor), values, image, label)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("report", help="score every model against a rater and find its size factor")
    one.add_argument("--models", type=Path, required=True, help="one folder of masks per model")
    one.add_argument("--reference", type=Path, required=True, help="the rater's masks, with the same file names")
    one.add_argument("--out", type=Path, help="also write the table to this CSV file")
    two = commands.add_parser("resize", help="resize all masks of a folder by one factor")
    two.add_argument("--masks", type=Path, required=True)
    two.add_argument("--factor", type=float, required=True, help="new area, or volume, divided by the old one")
    two.add_argument("--out", type=Path, required=True)
    for command in (one, two):
        command.add_argument("--label", type=int, help="use only this value of the masks (default: all but 0)")
    args = parser.parse_args(argv)
    if args.command == "resize":
        return resize(args.masks, args.factor, args.out, args.label)
    rows = [[f"{x:.2f}" if isinstance(x, float) else str(x) for x in row] for row in report(args.models, args.reference, args.label)]
    widths = [max(map(len, column)) for column in zip(COLUMNS, *rows)]
    for row in (COLUMNS, *rows):
        print("  ".join(cell.rjust(width) for cell, width in zip(row, widths)))
    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows((COLUMNS, *rows))


if __name__ == "__main__":
    main()
