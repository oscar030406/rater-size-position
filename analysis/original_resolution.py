"""Exchange the outlines at the resolution at which the raters drew them.

All other analyses use outlines of 256 x 256 pixels, the size of the images that the models see. Details that are lost when
outlines shrink to this size could make shape look less important than it is. Here the outlines keep the resolution of
the cut photographs: 800 pixels on a side for RIGA+, and for Chákṣu 0.35 times the shorter side of the photograph. Skin
images differ in size and are all brought to 1024 x 1024. The outlines of REFUGE are ellipses, which lose no shape when they
shrink, and are left out.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import io
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image

from analysis import common, references
from redraw import planar

SETTINGS = ("riga", "riga_taught", "refuge_to_chaksu", *common.SKIN)
SKIN_SIDE = 1024
CHAKSU_RATERS = [f"Expert {r}" for r in range(1, 6)]


def score_path(setting, structure):
    return common.SCORES / "original_resolution" / f"{setting}__{structure}.npz"


def read_gray(archive, name):
    with archive.open(name) as file, Image.open(file) as image:
        return np.asarray(image.convert("L"))


def riga_outlines():
    """Return read(i), the outlines of image i of the test images as (rater, structure, height, width)."""
    archive = ZipFile(common.DATASETS / "riga-masks/RIGAPlus.zip")
    names = [row["mask"].removesuffix(".tif") for base in (1, 2, 3) for split in ("train", "test")
             for row in csv.DictReader(io.StringIO(archive.read(f"MESSIDOR_Base{base}_{split}.csv").decode("utf-8-sig")))]

    def read(i):
        gray = np.stack([read_gray(archive, f"{names[i]}-{r}.tif") for r in range(1, 7)])
        # The files show the rim of the disc in white and the cup in gray.
        return np.stack((gray > 0, (gray >= 64) & (gray <= 192)), axis=1)

    return read


def disc_square(disc):
    """Rows and columns of the square around the disc, with a side of 0.35 times the shorter side of the image."""
    side = round(0.35 * min(disc.shape))
    corner = [min(max(0, round(places.mean()) - side // 2), n - side) for places, n in zip(np.nonzero(disc), disc.shape)]
    return tuple(slice(start, start + side) for start in corner)


def chaksu_outlines():
    """Return read(i), the outlines of image i of all images as (rater, structure, height, width), cut to the square around the disc."""
    files = []
    for split in ("Train", "Test"):
        archive, found = ZipFile(common.DATASETS / f"chaksu/{split}.zip"), {}
        for name in archive.namelist():
            path = PurePosixPath(name)
            if len(path.parts) == 6 and path.parts[1] == "3.0_Doctors_Annotations_Binary_OD_OC" and not path.name.startswith("."):
                _, _, rater, camera, structure, _ = path.parts
                found.setdefault((camera, path.stem), {})[rater, structure] = name
        files += [(archive, found[image]) for image in sorted(found)]

    def read(i):
        archive, names = files[i]
        masks = np.stack([[read_gray(archive, names[rater, structure]) == 255 for structure in ("Disc", "Cup")] for rater in CHAKSU_RATERS])
        return masks[(..., *disc_square(common.majority(masks[:, 0])))]

    return read


def skin_outlines(setting):
    """Return read(i), the outlines of image i of a pair of tools as (tool, 1, height, width).

    If a tool was used more than once on an image, the first drawing by annotator and file name counts.
    """
    folder, tools = common.DATASETS / "ima-plusplus", common.SKIN[setting]
    listed = {}
    with (folder / "seg_metadata.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            listed.setdefault((row["ISIC_id"], row["tool"]), []).append((row["annotator"], row["seg_filename"]))
    archive = ZipFile(folder / "segs.zip")
    names = {PurePosixPath(name).name: name for name in archive.namelist()}
    with np.load(common.ROOT / "data/skin_outlines.npz") as z:
        images = z["image_ids"][z["drawn"][:, [z["tools"].tolist().index(tool) for tool in tools]].all(axis=1)].tolist()

    def read(i):
        masks = []
        for tool in tools:
            with archive.open(names[min(listed[images[i], tool])[1]]) as file, Image.open(file) as image:
                masks.append(np.asarray(image.convert("L").resize((SKIN_SIDE, SKIN_SIDE), Image.Resampling.NEAREST)) >= 128)
        return np.stack(masks)[:, None]

    return read


def enlarged(logits, shape):
    """Bilinear interpolation of logits, as (run, height, width), to a larger height and width. Pixels are areas, not points."""
    import torch

    stack = torch.from_numpy(logits.astype(np.float32))[:, None]
    return torch.nn.functional.interpolate(stack, size=tuple(shape), mode="bilinear", align_corners=False)[:, 0].numpy()


def score_image(predictions, outlines, pairs):
    """Dice against each rater, and against the first rater of every pair with the size and position of the second.

    Also returns the pixels on which the two raters of each pair disagree, before and after this step, and all areas.
    """
    a, b = pairs.T
    redrawn = planar.redraw_pairs(outlines, pairs)
    window = (slice(None), *planar.region(planar.box_of(outlines.any(axis=0) | redrawn.any(axis=0))))
    masks, inside = np.concatenate((outlines, redrawn))[window], predictions[window]
    flat, predicted = (x.reshape(len(x), -1).astype(np.float32) for x in (masks, inside))
    areas, prediction_areas = masks.sum(axis=(1, 2)), predictions.sum(axis=(1, 2))
    dice = planar.dice_from_counts(predicted @ flat.T, prediction_areas[:, None] + areas)
    k = len(outlines)
    disputed = areas[:, None] + areas[:k] - 2 * (flat @ flat[:k].T)
    return {"native": dice[:, :k], "redrawn": dice[:, k:], "disputed": disputed[a, b], "disputed_after": disputed[k + np.arange(len(pairs)), b],
            "reference_areas": areas[:k], "prediction_areas": prediction_areas, "sides": outlines.shape[1]}


def score(setting):
    """Score the enlarged predictions of one setting. This holds the logits of all runs in memory, 9 GB for riga_taught."""
    raters, _, runs, images = common.load_setting(setting)
    runs = [run for run, keep in zip(runs, common.main_runs([run[0] for run in runs])) if keep]
    read = skin_outlines(setting) if setting in common.SKIN else chaksu_outlines() if setting == "refuge_to_chaksu" else riga_outlines()
    logits = []
    for _, _, path in runs:
        with np.load(path) as z:
            logits.append(z["logits"][images])
    pairs = planar.ordered_pairs(len(raters))
    names = common.structures(setting)

    def one(i):
        masks = read(i)
        return [score_image(enlarged(np.stack([x[i, j] for x in logits]), masks.shape[2:]) >= 0, masks[:, j], pairs) for j in range(len(names))]

    with ThreadPoolExecutor(common.WORKERS) as pool:
        rows = list(pool.map(one, range(len(images))))
    for j, structure in enumerate(names):
        common.save_npz(score_path(setting, structure), **{name: np.stack([row[j][name] for row in rows]) for name in rows[0][j]})


def parts(native, redrawn, control, run_models, pairs, models, raters):
    """The typical change of a gap, and how much of it shape changes, and the control leaves, in percent."""
    tables = common.mean_table(np.concatenate((native, redrawn, control), axis=2).astype(np.float64), run_models)
    k, n = native.shape[2], len(pairs)
    whole, steps = references.gaps_of_pairs(tables[:, :k], tables[:, k:].reshape(-1, 2, n), pairs, models, raters)
    u, v = np.triu_indices(models.sum(), k=1)
    left = references.left_pct(references.shares(whole, steps))
    return {"typical_change_pp": float(planar.rms(whole[:, u] - whole[:, v])), "shape_pct": float(left[0]), "control_pct": float(left[1])}


def summarize_structure(setting, structure):
    data = references.load(setting, structure)
    runs, pairs = common.main_runs(data["models"]), data["pairs"]
    models, run_models = common.model_index(data["models"][runs])
    redrawn = references.with_random_control(data)[:, runs]
    small = [data["native"][:, runs], *(redrawn[:, :, references.REPORTED.index(method)] for method in ("size_position", "random_pixels"))]
    with np.load(score_path(setting, structure)) as z:
        original = [z["native"], z["redrawn"], planar.random_correction(
            *(z[name] for name in ("native", "disputed", "disputed_after", "reference_areas", "prediction_areas")), pairs)]
        sides = z["sides"]
    report = {}
    for group, members in common.shared_groups(setting, models, data["raters"]).items():
        found = {name: parts(*scores, run_models, pairs, *members) for name, scores in (("original", original), ("small", small))}
        report[group] = {**found, "shape_original_minus_small_pct": found["original"]["shape_pct"] - found["small"]["shape_pct"]}
    return {"side_pixels": [int(sides.min()), int(np.median(sides)), int(sides.max())], "groups": report}


def summarize():
    return {"original_resolution": {"settings": {s: {t: summarize_structure(s, t) for t in common.structures(s)} for s in SETTINGS}}}
