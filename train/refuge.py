"""REFUGE, outlined by seven raters.

The first 320 of the 400 training images, by identifier, are for training, and the last 80 for testing with the same
camera. The 800 validation and test images come from another camera. The images are cut around the disc, so that the
outlines are needed for the test images as well.
"""
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
import torch

from analysis import common
from train import eyes, loop

ARCHITECTURES, SEEDS = eyes.ARCHITECTURES, eyes.SEEDS
HALF = torch.float16


def read_mask(data):
    """The outlined region is dark in some files and bright in others, but it always covers less than half of the image."""
    values = eyes.read(data, "L")
    return values < 200 if (values < 200).mean() <= 0.5 else values > 55


def read_part(archive, part):
    """Images and masks (rater, disc and cup, height, width) of one part, by identifier."""
    folder = f"REFUGE-Multirater/{part}/"
    for case in sorted({PurePosixPath(name).parent.name for name in archive.namelist() if name.startswith(folder) and name.endswith(".jpg")}):
        path = f"{folder}{case}/{case}"
        image = eyes.read(archive.read(f"{path}.jpg"), "RGB")
        masks = np.array([[read_mask(archive.read(f"{path}_seg_{structure}_{rater}.png")) for structure in common.STRUCTURES]
                          for rater in range(1, 8)])
        square = eyes.disc_square(masks[:, 0].any(axis=0))
        yield eyes.shrink(image[square]), np.array([[eyes.shrink_mask(mask[square]) for mask in pair] for pair in masks])


def prepare():
    if eyes.prepared("refuge_train", "refuge_validation", "refuge_test"):
        return
    with ZipFile(common.DATASETS / "refuge-multirater/REFUGE-Multirater.zip") as archive:
        images, masks = zip(*read_part(archive, "Training-400"))
        eyes.save("refuge_train", images[:320], masks[:320])
        eyes.save("refuge_validation", images[320:], masks[320:])
        eyes.save("refuge_test", *zip(*read_part(archive, "Validation-400"), *read_part(archive, "Test-400")))


def train(archs, seeds):
    images, masks = eyes.load_images("refuge_train"), eyes.load_masks("refuge_train")
    tests = {"refuge_source": eyes.load_images("refuge_validation"), "refuge": eyes.load_images("refuge_test")}
    for arch, seed in loop.missing_runs("refuge", archs, seeds):
        model = loop.fit(arch, seed, images, masks, epochs=140 if arch == "nnunet_2d" else 100, half=HALF)
        loop.save_weights("refuge", arch, seed, model)
        for setting, test in tests.items():
            loop.save_logits(setting, arch, seed, loop.predict(model, arch, test, half=HALF))
