"""Chákṣu, outlined by five raters, and the exchange of models with REFUGE, which has to be trained first."""
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np

from analysis import common
from train import eyes, loop, refuge

ARCHITECTURES, SEEDS = eyes.ARCHITECTURES, eyes.SEEDS


def read_part(part):
    """Images and masks (rater, disc and cup, height, width) of one part, by camera and name."""
    with ZipFile(common.DATASETS / f"chaksu/{part}.zip") as archive:
        images, outlines = {}, {}
        for name in archive.namelist():
            path = PurePosixPath(name)
            if name.endswith("/") or path.name.startswith("."):
                continue
            if path.parts[1] == "1.0_Original_Fundus_Images":
                images[path.parts[2], path.stem] = name
            elif path.parts[1] == "3.0_Doctors_Annotations_Binary_OD_OC":
                rater, camera, structure = path.parts[2:5]
                outlines[camera, path.stem, rater, structure] = name
        for camera, case in sorted(images):
            image = eyes.read(archive.read(images[camera, case]), "RGB")
            masks = np.array([[eyes.read(archive.read(outlines[camera, case, f"Expert {rater}", structure]), "L") > 0
                               for structure in ("Disc", "Cup")] for rater in range(1, 6)])
            square = eyes.disc_square(common.majority(masks[:, 0]))
            yield eyes.shrink(image[square]), np.array([[eyes.shrink_mask(mask[square]) for mask in pair] for pair in masks])


def prepare():
    refuge.prepare()
    if eyes.prepared("chaksu_all", "chaksu_test"):
        return
    training, test = list(read_part("Train")), list(read_part("Test"))
    eyes.save("chaksu_test", *zip(*test))
    eyes.save("chaksu_all", *zip(*training, *test))


def train(archs, seeds):
    test, images, masks = eyes.load_images("chaksu_test"), eyes.load_images("chaksu_all"), eyes.load_masks("chaksu_all")
    n = len(images) - len(test)         # the test images come last
    for arch, seed in loop.missing_runs("chaksu", archs, seeds):
        model = loop.fit(arch, seed, images[:n], masks[:n], epochs=140 if arch == "nnunet_2d" else 100, half=refuge.HALF)
        loop.save_weights("chaksu", arch, seed, model)
        loop.save_logits("chaksu", arch, seed, loop.predict(model, arch, test, half=refuge.HALF))
    eyes.apply_models("chaksu", "chaksu_to_refuge", eyes.load_images("refuge_test"), archs, seeds, refuge.HALF)
    eyes.apply_models("refuge", "refuge_to_chaksu", images, archs, seeds, refuge.HALF)
