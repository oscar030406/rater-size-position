"""RIGA+, outlined by six raters: models that learned from the majority vote, and models that each learned from one rater.

Training uses the images of BinRushed and Magrabia, and testing those of MESSIDOR.
"""
import csv
import io
from zipfile import ZipFile

import numpy as np

from analysis import common
from train import eyes, loop

ARCHITECTURES, SEEDS = eyes.ARCHITECTURES, eyes.SEEDS
PARTS = {"riga_train": ("BinRushed_train", "Magrabia_train"),
         "riga_test": [f"MESSIDOR_Base{base}_{part}" for base in (1, 2, 3) for part in ("train", "test")]}


def read_part(archive, part):
    """Images and masks (rater, disc and cup, height, width) in the order of a list in the archive."""
    for row in csv.DictReader(io.StringIO(archive.read(f"{part}.csv").decode("utf-8-sig"))):
        labels = [eyes.read(archive.read(f"{row['mask'].removesuffix('.tif')}-{rater}.tif"), "L") for rater in range(1, 7)]
        # Gray is the cup, and white the rest of the disc.
        masks = [[eyes.shrink_mask(x > 0), eyes.shrink_mask((x >= 64) & (x <= 192))] for x in labels]
        yield eyes.shrink(eyes.read(archive.read(row["image"]), "RGB")), np.array(masks)


def prepare():
    if eyes.prepared(*PARTS):
        return
    with ZipFile(common.DATASETS / "riga-masks/RIGAPlus.zip") as archive:
        for name, parts in PARTS.items():
            eyes.save(name, *zip(*(case for part in parts for case in read_part(archive, part))))


def train(archs, seeds):
    images, test = eyes.load_images("riga_train"), eyes.load_images("riga_test")
    masks = eyes.load_masks("riga_train")
    for arch, seed in loop.missing_runs("riga", archs, seeds):
        # The nnU-Net style network stops after 200 of 250 planned epochs, like the others.
        model = loop.fit(arch, seed, images, masks, epochs=250 if arch == "nnunet_2d" else 200, last_epoch=200)
        loop.save_logits("riga", arch, seed, loop.predict(model, arch, test))
    for rater in (f"R{i}" for i in range(1, 7)):
        masks = eyes.load_masks("riga_train", rater)
        names = [f"{rater}/{arch}" for arch in common.TAUGHT_ARCHITECTURES if arch in archs]
        for name, seed in loop.missing_runs("riga_taught", names, [s for s in seeds if s < 3]):
            arch = name.split("/")[1]
            model = loop.fit(arch, seed, images, masks, epochs=150 if arch == "nnunet_2d" else 120)
            loop.save_logits("riga_taught", name, seed, loop.predict(model, arch, test))
