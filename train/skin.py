"""Skin lesions: ISIC 2018, task 1, for training and the test images, and the outlines of IMA++ by three annotation tools."""
from collections import defaultdict
import csv
from pathlib import PurePosixPath
import random
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from analysis import common
from train import eyes, loop

ARCHITECTURES = ("segformer_b0", "unet_r34", "deeplabv3_r50", "fpn_convnext", "unet_scratch")
SEEDS = (0, 1, 2)
HALF = torch.float16
TOOLS = ("T1", "T2", "T3")
# Trained on 2,075 of the 2,594 training images.
SPLIT_SEED, TRAINING_IMAGES = 20261123, 2075


def by_name(archive, ending):
    return {PurePosixPath(name).name.removesuffix(ending): name for name in archive.namelist() if name.endswith(ending)}


def read_mask(data):
    """Resize the outlined region, which is white, to 256 x 256 pixels."""
    values = Image.fromarray(eyes.read(data, "L")).resize((eyes.SIDE, eyes.SIDE), Image.Resampling.NEAREST)
    return np.asarray(values) >= 128


def read_rows(name):
    with open(common.DATASETS / "ima-plusplus" / name, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def prepare():
    paths = [common.ROOT / "data" / f"skin_{name}.npz" for name in ("train", "images", "outlines")]
    if all(path.exists() for path in paths):
        return
    folder = common.DATASETS / "isic2018"
    with ZipFile(folder / "ISIC2018_Task1-2_Training_Input.zip") as scans, ZipFile(folder / "ISIC2018_Task1_Training_GroundTruth.zip") as drawn:
        images, masks = by_name(scans, ".jpg"), by_name(drawn, "_segmentation.png")
        training_ids = sorted(images)
        chosen = list(training_ids)
        random.Random(SPLIT_SEED).shuffle(chosen)
        chosen = chosen[:TRAINING_IMAGES]
        common.save_npz(paths[0], images=np.stack([eyes.shrink(eyes.read(scans.read(images[i]), "RGB")) for i in chosen]),
                        masks=np.stack([read_mask(drawn.read(masks[i]))[None] for i in chosen]))
    with ZipFile(folder / "ISIC2018_Task1-2_Test_Input.zip") as scans:
        images = by_name(scans, ".jpg")
        test_ids = sorted(images)
        common.save_npz(paths[1], images=np.stack([eyes.shrink(eyes.read(scans.read(images[i]), "RGB")) for i in test_ids]))
    common.save_npz(paths[2], **read_outlines(training_ids, test_ids))


def read_outlines(training_ids, test_ids):
    """The test images that were outlined with several tools, without those of patients who also have a training image.

    ``masks`` is (image, tool, height, width / 8), ``drawn`` tells which of them exist, and ``images`` holds the places among
    the test images. If a tool was used several times, the first outline in the order of rater and file name counts.
    """
    patients = {row["isic_id"]: row["patient_id"].strip() for row in read_rows("img_metadata.csv")}
    trained = {patients.get(i, "") for i in training_ids} - {""}
    files = defaultdict(list)
    for row in read_rows("seg_metadata.csv"):
        files[row["ISIC_id"], row["tool"]].append((row["annotator"], row["seg_filename"]))
    images = [k for k, i in enumerate(test_ids) if sum((i, tool) in files for tool in TOOLS) > 1 and patients.get(i, "") not in trained]
    drawn = np.array([[(test_ids[k], tool) in files for tool in TOOLS] for k in images])
    masks = np.zeros((len(images), len(TOOLS), eyes.SIDE, eyes.SIDE), dtype=bool)
    with ZipFile(common.DATASETS / "ima-plusplus/segs.zip") as archive:
        paths = by_name(archive, ".png")
        for a, b in np.argwhere(drawn):
            _, name = min(files[test_ids[images[a]], TOOLS[b]])
            masks[a, b] = read_mask(archive.read(paths[name.removesuffix(".png")]))
    return {"tools": TOOLS, "images": images, "image_ids": [test_ids[k] for k in images], "drawn": drawn, "masks": np.packbits(masks, axis=-1)}


def one_rate(arch, model, epochs):
    """AdamW with one rate for all weights and a cosine schedule."""
    rate = {"unet_scratch": 1e-3, "segformer_b0": 6e-5}.get(arch, 3e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=1e-4 if arch == "unet_scratch" else 1e-2)
    return optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)


def train(archs, seeds):
    with np.load(common.ROOT / "data/skin_train.npz") as z:
        images, masks = z["images"], z["masks"]
    with np.load(common.ROOT / "data/skin_images.npz") as z:
        test = z["images"]
    for setting, loss, mine in (("skin_bce", loop.cross_entropy, ARCHITECTURES), ("skin_bce_dice", loop.mixed_loss, ("segformer_b0", "unet_r34"))):
        for arch, seed in loop.missing_runs(setting, [arch for arch in mine if arch in archs], seeds):
            size = 16 if setting == "skin_bce" and arch in ("segformer_b0", "unet_r34") else 8
            model = loop.fit(arch, seed, images, masks, epochs=80 if arch == "unet_scratch" else 50, batch_size=size, half=HALF,
                             loss=loss, optimization=one_rate)
            loop.save_logits(setting, arch, seed, loop.predict(model, arch, test, batch_size=size, half=HALF))
