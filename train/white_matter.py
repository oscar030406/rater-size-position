"""White-matter lesions in brain MRI: WMH 2017, with three scanners. Every model learns from the scans of one of them.

The networks see the FLAIR and T1 images slice by slice, without skull and scalp. The models learn from the first rater, O1,
on what the release calls its test part. Its training part has the outlines of all three raters and is used for testing.
"""
import nibabel as nib
import numpy as np
from scipy import ndimage

from analysis import common
from train import loop

ARCHITECTURES = ("nnunet_2d", "deeplabv3_r50", "fpn_convnext", "unet_r34", "segformer_b0", "unet_scratch")
SEEDS = (0, 1, 2)
SCANNERS = {"utrecht": "Utrecht", "singapore": "Singapore", "ge3t": "Amsterdam/GE3T"}
RATERS = ("O1", "O3", "O4")
SIDE = 256
MOST_BRIGHT = 2.5           # times the median of deep tissue


def load(path):
    """A volume with the slices first."""
    return np.moveaxis(np.asarray(nib.load(path).dataobj), 2, 0)


def deep_tissue(flair, spacing):
    """The voxels more than 25 mm inside the head, whose brightness differs least between scanners."""
    head = flair > 0.1 * np.percentile(flair[flair != 0], 99)
    head = np.stack([ndimage.binary_fill_holes(ndimage.binary_opening(s, iterations=2)) for s in head])
    return ndimage.distance_transform_edt(head, sampling=spacing) > 25


def disk(radius, spacing):
    """All voxels of a slice within a radius in mm, as a structuring element."""
    reach = [int(radius / s) for s in spacing]
    y, x = np.mgrid[-reach[0]:reach[0] + 1, -reach[1]:reach[1] + 1]
    return (np.hypot(y * spacing[0], x * spacing[1]) <= radius)[None]


def brain_region(flair, t1, spacing):
    """Find the brain, because the scalp is bright on some scanners and dark on others.

    Brightness counts in multiples of deep tissue. Voxels of middling brightness are eroded until the scalp comes off, the
    largest piece grows back, and gaps are closed so that folds and lesions at the surface stay inside.
    """
    below_scalp = flair < 2.2
    tissue = (t1 > 0.45) & (t1 < 1.8) & (flair > 0.35) & below_scalp
    core = ndimage.binary_erosion(tissue, disk(3, spacing))
    pieces, _ = ndimage.label(core, np.ones((3, 3, 3)))
    core = pieces == 1 + np.bincount(pieces[core] - 1).argmax()
    grown = ndimage.binary_dilation(core, disk(4.5, spacing))
    grown &= ndimage.binary_dilation(tissue, disk(1, spacing)) & below_scalp
    pad = int(12 / min(spacing)) + 1
    closed = ndimage.binary_closing(np.pad(grown, ((0, 0), (pad, pad), (pad, pad))), disk(12, spacing))
    return np.stack([ndimage.binary_fill_holes(s) for s in closed[:, pad:-pad, pad:-pad]])


def read_scan(folder):
    """The images (slice, FLAIR and T1, height, width) as bytes, zero outside the brain, and the spacing (slice, height, width) in mm."""
    spacing = np.linalg.norm(nib.load(folder / "pre/FLAIR.nii.gz").affine[:3, :3], axis=0)[[2, 0, 1]]
    flair, t1 = (load(folder / f"pre/{name}.nii.gz") for name in ("FLAIR", "T1"))
    tissue = deep_tissue(flair, spacing)
    flair, t1 = (x / np.median(x[tissue]) for x in (flair, t1))
    region = brain_region(flair, t1, spacing[1:])
    images = np.stack([np.round(x.clip(0, MOST_BRIGHT) * (255 / MOST_BRIGHT)).astype(np.uint8) for x in (flair, t1)], axis=1)
    return np.where(region[:, None], images, 0), region, spacing


def pad_to_square(slices):
    """Center slices in squares of 256 x 256 pixels."""
    sides = [((SIDE - n) // 2, SIDE - n - (SIDE - n) // 2) for n in slices.shape[-2:]]
    return np.pad(slices, [(0, 0)] * (slices.ndim - 2) + sides)


def cut_to(shape, slices):
    top, left = ((SIDE - n) // 2 for n in shape)
    return slices[..., top:top + shape[0], left:left + shape[1]]


def scans(part, scanner):
    return sorted((common.DATASETS / "wmh2017" / part / SCANNERS[scanner]).iterdir(), key=lambda folder: int(folder.name))


def prepare():
    data = common.ROOT / "data"
    if all((data / f"white_matter_{name}.npz").exists() for name in (*SCANNERS, "images", "outlines")):
        return
    for scanner in SCANNERS:
        images, masks = [], []
        for folder in scans("test", scanner):
            image, region, _ = read_scan(folder)
            brain = region.sum(axis=(1, 2)) > 0.01 * SIDE**2
            images.append(pad_to_square(image[brain]))
            masks.append(pad_to_square(load(folder / "wmh.nii.gz")[brain, None] == 1))
        common.save_npz(data / f"white_matter_{scanner}.npz", images=np.concatenate(images), masks=np.concatenate(masks))
    images, outlines, spacings, scanners = {}, {}, [], []
    for scanner in SCANNERS:
        for folder in scans("training", scanner):
            images[folder.name], _, spacing = read_scan(folder)
            others = [common.DATASETS / f"wmh2017/additional_annotations/observer_{rater.lower()}" / "training" / SCANNERS[scanner]
                      / folder.name / "result.nii.gz" for rater in RATERS[1:]]
            # Label 2 marks other disease.
            outlines[folder.name] = np.packbits([load(path) == 1 for path in (folder / "wmh.nii.gz", *others)], axis=-1)
            spacings.append(spacing)
            scanners.append(scanner)
    common.save_npz(data / "white_matter_images.npz", **images)
    common.save_npz(data / "white_matter_outlines.npz", raters=RATERS, cases=list(outlines), scanners=scanners, spacing_mm=spacings, **outlines)


def outputs(model, arch):
    """Yield the logits of every test scan, and the largest volume that a rater outlined in it."""
    with np.load(common.ROOT / "data/white_matter_images.npz") as stored, np.load(common.ROOT / "data/white_matter_outlines.npz") as outlines:
        for case in outlines["cases"].tolist():
            images = stored[case]
            logits = cut_to(images.shape[-2:], loop.predict(model, arch, pad_to_square(images)[:, (0, 1, 0)])[:, 0])
            # Outside the brain the images are zero. No lesion can lie there, and training shows no slice without brain.
            yield case, np.where(images.any(axis=1), logits, -np.inf), int(common.unpack(outlines[case]).sum(axis=(1, 2, 3)).max())


def train(archs, seeds):
    for scanner in SCANNERS:
        runs = loop.missing_runs("white_matter", [f"{scanner}/{arch}" for arch in archs], seeds)
        with np.load(common.ROOT / f"data/white_matter_{scanner}.npz") as z:
            images, masks = z["images"][:, (0, 1, 0)], z["masks"]
        for name, seed in runs:
            arch = name.split("/")[1]
            model = loop.fit(arch, seed, images, masks, updates=5000 if arch == "nnunet_2d" else 4000, loss=loop.mixed_loss_of_batch)
            loop.save_voxels("white_matter", name, seed, outputs(model, arch))
