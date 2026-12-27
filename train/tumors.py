"""Pancreatic tumors in CT: CURVAS-PDACVI, outlined by four radiologists. Every model learns from one of them.

A cube around each tumor is cut out of the scan and the outlines, with voxels of 1 mm. It is centered on the annotation that
came with the scan from the PANORAMA data set, whose author is none of the four radiologists.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from itertools import combinations
import json
from zipfile import ZipFile

import nibabel as nib
import numpy as np
import torch

from analysis import common
from train import loop

ARCHITECTURES = ("segformer_b0", "unet_r34", "fpn_convnext", "nnunet_2d")
SEEDS = (0, 1, 2)
# The release misspells its second archive. One outline of the test scans reaches beyond 256 mm.
ARCHIVES = {"training": "training_set.zip", "validation": "valididation_set.zip", "test": "testing_set.zip"}
SIDES = {"training": 256, "validation": 256, "test": 288}
RATERS = ("R2", "R3", "R4", "R5")       # annotations 2 to 5. Annotation 1 is that of PANORAMA
AIR = -1000                             # Hounsfield units beyond the scan
SOFT_TISSUE = (-125, 275)               # Hounsfield units that become 0 and 255
STRIDE = 3                              # voxels between the three slices of one input, and between the slices used for training
WORKERS = 6


# ---------- preparation ----------

def load(archive, name):
    """One volume with axes that run to the left, to the back and to the head."""
    image = nib.Nifti1Image.from_bytes(gzip.decompress(archive.read(name)))
    return image.as_reoriented(nib.orientations.ornt_transform(nib.io_orientation(image.affine), nib.orientations.axcodes2ornt("LPS")))


def places(center, spacing, side):
    """Fractional places, on an axis of the scan, of the voxels of a cube around a center."""
    return center + (np.arange(side) - (side - 1) / 2) / spacing


def cut(volume, center, spacing, outside, side):
    """A cube of 1 mm voxels around a center of the scan, by linear interpolation along one axis after the other.

    The cube has the slices from feet to head first, and then the rows from front to back.
    """
    at = [places(c, s, side) for c, s in zip(center, spacing)]
    # Only the voxels that the cube needs are read.
    windows = [slice(max(int(np.floor(place[0])), 0), min(int(np.floor(place[-1])) + 2, n)) for place, n in zip(at, volume.shape)]
    values = np.asarray(volume[tuple(windows)]).astype(np.float32)
    for axis, (place, window) in enumerate(zip(at, windows)):
        size = values.shape[axis]
        values = np.moveaxis(np.pad(values, [(int(k == axis),) * 2 for k in range(3)], constant_values=outside), axis, 0)
        place = np.clip(place - window.start, -1, size)
        low = np.minimum(np.floor(place).astype(int), size - 1)
        share = (place - low).astype(np.float32)[:, None, None]
        values = np.moveaxis((1 - share) * values[low + 1] + share * values[low + 2], 0, axis)
    return values.transpose(2, 1, 0)


def box_of(masks):
    """The first voxel of the box that holds all masks, and the box as slices."""
    ends = [np.flatnonzero(masks.any(axis=axes)) for axes in ((0, 2, 3), (0, 1, 3), (0, 1, 2))]
    return np.array([axis[0] for axis in ends]), tuple(slice(axis[0], axis[-1] + 1) for axis in ends)


def reach_of(mask, middle, spacing):
    """How far a mask reaches from a point along any axis, in mm."""
    return max(max(abs(axis.min() - c - .5), abs(axis.max() - c + .5)) * s for axis, c, s in zip(np.nonzero(mask), middle, spacing))


def dice(a, b):
    return 2 * np.count_nonzero(a & b) / (np.count_nonzero(a) + np.count_nonzero(b))


def read_case(job):
    """The image and the outlines of the four radiologists in the cube of a case, the slices that the scan covers, and facts about it."""
    split, folder = job
    side = SIDES[split]
    with ZipFile(common.DATASETS / "curvas-pdacvi/raw" / ARCHIVES[split]) as archive:
        scan = load(archive, f"{folder}/image.nii.gz")
        masks = np.stack([np.asarray(load(archive, f"{folder}/annotation_{i}.nii.gz").dataobj) != 0 for i in range(1, 6)])
    corner, box = box_of(masks)
    masks = masks[(slice(None), *box)]
    spacing, middle = np.linalg.norm(scan.affine[:3, :3], axis=0), np.array([axis.mean() for axis in np.nonzero(masks[0])])
    low, high = SOFT_TISSUE
    values = cut(scan.dataobj, middle + corner, spacing, AIR, side)
    image = np.rint((np.clip(values, low, high) - low) * (255 / (high - low))).astype(np.uint8)
    cubes = np.stack([cut(mask, middle, spacing, 0, side) >= .5 for mask in masks])
    height = places((middle + corner)[2], spacing[2], side)
    facts = {"case": folder.rsplit("/", 1)[-1], "split": split, "slice_spacing_mm": float(spacing[2]), "side_mm": side,
             "volumes_cm3": (masks[1:].sum(axis=(1, 2, 3)) * spacing.prod() / 1000).tolist(),
             "farthest_mm": max(reach_of(mask, middle, spacing) for mask in masks[1:]),
             "change_of_dice_by_the_grid_pp":
                 100 * max(abs(dice(cubes[i], cubes[j]) - dice(masks[i], masks[j])) for i, j in combinations(range(5), 2))}
    return image, np.packbits(cubes[1:], axis=-1), (height >= -.5) & (height <= scan.shape[2] - .5), facts


def with_neighbors(volume, slices):
    """Each slice between those on both sides at a distance of STRIDE, as three channels."""
    return volume[np.clip(slices[:, None] + np.array([-STRIDE, 0, STRIDE]), 0, len(volume) - 1)]


def prepare():
    data = common.ROOT / "data"
    if all((data / name).exists() for name in ("tumor_train.npz", "tumor_images.npz", "tumor_outlines.npz", "tumor_cases.json")):
        return
    jobs = []
    for split, name in ARCHIVES.items():
        with ZipFile(common.DATASETS / "curvas-pdacvi/raw" / name) as archive:
            jobs += [(split, path.rsplit("/", 1)[0]) for path in sorted(archive.namelist()) if path.endswith("/image.nii.gz")]
    images, masks, facts, scans, outlines = [], [], [], {}, {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for image, drawn, scanned, about in pool.map(read_case, jobs):
            facts.append(about)
            if about["split"] == "test":
                scans[about["case"]], scans[f"{about['case']}__scanned"], outlines[about["case"]] = image, scanned, drawn
            else:
                slices = np.arange(STRIDE // 2, len(image), STRIDE)
                slices = slices[scanned[slices]]
                images.append(with_neighbors(image, slices))
                masks.append(drawn[:, slices])
    common.save_npz(data / "tumor_train.npz", images=np.concatenate(images), masks=np.concatenate(masks, axis=1))
    common.save_npz(data / "tumor_images.npz", **scans)
    common.save_npz(data / "tumor_outlines.npz", raters=RATERS, cases=list(outlines), **outlines)
    (data / "tumor_cases.json").write_text(json.dumps(facts, indent=1) + "\n", encoding="utf-8")


# ---------- training ----------

def outputs(model, arch, side):
    """Yield the logits of every test scan. ``side`` is that of the cubes from which the model learned.

    Those have the tumor in the middle, and a network can tell from the edges of its input where that is. In larger inputs
    it then misses the tumor. All voxels farther out and slices beyond the scan get minus infinity.
    """
    with np.load(common.ROOT / "data/tumor_images.npz") as scans:
        for case in (name for name in scans.files if not name.endswith("__scanned")):
            volume = scans[case]
            rim = (len(volume) - side) // 2
            middle = (slice(rim, rim + side),) * 3
            slices = np.flatnonzero(scans[f"{case}__scanned"][middle[0]])
            # Searching for the fastest convolution takes seconds for every new batch size.
            with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True):
                found = loop.predict(model, arch, with_neighbors(volume[middle], slices), half=torch.float32)[:, 0]
            logits = np.full(volume.shape, -np.inf, dtype=np.float32)
            logits[middle][slices] = found
            yield case, logits, 0


def train(archs, seeds):
    with np.load(common.ROOT / "data/tumor_train.npz") as z:
        images, masks = z["images"], z["masks"]
    for i, rater in enumerate(RATERS):
        drawn = common.unpack(masks[i])[:, None]
        for name, seed in loop.missing_runs("tumor", [f"{rater}/{arch}" for arch in archs], seeds):
            arch = name.split("/")[1]
            model = loop.fit(arch, seed, images, drawn, updates=5000 if arch == "nnunet_2d" else 4000, loss=loop.mixed_loss_of_batch,
                             optimization=partial(loop.warmup_and_decay, warmup=2))
            loop.save_voxels("tumor", name, seed, outputs(model, arch, images.shape[-1]))
