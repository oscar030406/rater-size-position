"""Abdominal CT: CURVAS, with the pancreas, the kidneys and the liver outlined by three radiologists.

The scans have to be converted first. In data/raw/curvas, the folders curvas_CT_normalized_train and curvas_CT_normalized_test
hold image_<patient>.nii.gz and label_<patient>_<rater>.nii.gz, with raters 1 to 3. The images are cut to -125 to 275 Hounsfield
units, which become 0 to 255, and have slices of 256 x 256 pixels. The organs have the labels 1 to 3.
"""
import nibabel as nib
import numpy as np

from analysis import common
from analysis.organs import ORGANS
from train import loop

ARCHITECTURES = ("nnunet_2d", "deeplabv3_r50", "fpn_convnext", "unet_r34", "segformer_b0", "unet_scratch")
SEEDS = (0, 1, 2)
TRAINING_PATIENTS = 16      # of the 20 in the training part


def patients(part):
    folder = common.DATASETS / "curvas" / f"curvas_CT_normalized_{part}"
    return folder, sorted(int(path.name.removeprefix("image_").removesuffix(".nii.gz")) for path in folder.glob("image_*.nii.gz"))


def read_patient(folder, patient):
    """Every slice between its neighbors, as (slice, 3, height, width), and the masks (rater, slice, organ, height, width)."""
    def load(name):
        # Some scans have 257 pixels.
        return np.rint(nib.load(folder / f"{name}.nii.gz").get_fdata()[:256, :256]).transpose(2, 0, 1)

    scan = load(f"image_{patient}").clip(0, 255).astype(np.uint8)
    slices = np.arange(len(scan))
    labels = [load(f"label_{patient}_{rater}") for rater in (1, 2, 3)]
    masks = np.stack([np.stack([label == organ for organ in range(1, len(ORGANS) + 1)], axis=1) for label in labels])
    return scan[np.clip(slices[:, None] + [-1, 0, 1], 0, len(scan) - 1)], masks


def dice_at_volume(logits, drawn):
    """Dice of the voxels with the highest logits, as many as the rater drew. Of equal logits at the edge, each counts in part."""
    count = np.count_nonzero(drawn)
    if not count:
        return 1.0
    values = logits.ravel()
    lowest = np.partition(values, -count)[-count]
    above, edge = logits > lowest, logits == lowest
    share = (count - np.count_nonzero(above)) / np.count_nonzero(edge)
    return (np.count_nonzero(above & drawn) + share * np.count_nonzero(edge & drawn)) / count


def score(model, arch):
    """The scores of all test patients, with the axes (patient, rater, organ) or (patient, organ). Volumes are shares of the scan."""
    folder, numbers = patients("test")
    rows = {"dice": [], "dice_at_rater_volume": [], "volumes": [], "rater_volumes": []}
    for patient in numbers:
        images, masks = read_patient(folder, patient)
        logits = loop.predict(model, arch, images)
        found = logits >= 0
        volumes, drawn = found.sum(axis=(0, 2, 3)), masks.sum(axis=(1, 3, 4))
        both = (masks & found).sum(axis=(1, 3, 4))
        rows["dice"].append(np.where(drawn + volumes > 0, 2 * both / np.maximum(drawn + volumes, 1), 1))
        rows["dice_at_rater_volume"].append([[dice_at_volume(logits[:, k], mask[:, k]) for k in range(len(ORGANS))] for mask in masks])
        rows["volumes"].append(volumes / found[:, 0].size)
        rows["rater_volumes"].append(drawn / found[:, 0].size)
    return {name: np.array(values, dtype=np.float32) for name, values in rows.items()}


def prepare():
    """The converted scans are read as they are."""


def train(archs, seeds):
    folder, numbers = patients("train")
    images, masks = zip(*((x, common.majority(drawn)) for x, drawn in (read_patient(folder, n) for n in numbers[:TRAINING_PATIENTS])))
    images, masks = np.concatenate(images), np.concatenate(masks)
    for arch, seed in loop.missing_runs("organs", archs, seeds):
        model = loop.fit(arch, seed, images, masks, epochs=60 if arch == "nnunet_2d" else 45)
        common.save_npz(loop.run_path("organs", arch, seed), **score(model, arch))
