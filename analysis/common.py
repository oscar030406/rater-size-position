"""What all analyses share: where the predictions and outlines are, groups of models and raters, and the bootstrap."""
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from redraw import planar

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "scores"
# One folder per downloaded data set.
DATASETS = Path(os.environ.get("DATASETS_DIR", ROOT / "data/raw"))
RESULTS = ROOT / "results.json"
WORKERS = 6

STRUCTURES = ("disc", "cup")
# Every setting of models and eye images, with the file of the raters' outlines in data/.
EYES = {"refuge": "refuge_test", "refuge_source": "refuge_validation", "chaksu_to_refuge": "refuge_test",
        "refuge_to_chaksu": "chaksu_all", "chaksu": "chaksu_test", "riga": "riga_test", "riga_taught": "riga_test"}
# Two ways to outline the same skin lesion, by annotation tool.
SKIN = {"skin_T2_T1": ("T2", "T1"), "skin_T2_T3": ("T2", "T3"), "skin_T1_T3": ("T1", "T3")}
SKIN_LOSSES = ("bce_dice", "bce")
REFUGE = ("refuge", "refuge_source", "chaksu_to_refuge")
# Settings in which every model learned from one rater. The models are named rater/architecture.
TAUGHT_BY_ONE = ("riga_taught", "tumor")
TAUGHT_ARCHITECTURES = ("fpn_convnext", "nnunet_2d", "segformer_b0", "unet_r34")
# Raters whose cups or tumors differ most in size from those of the others.
EXTREME_RATERS = {**dict.fromkeys(REFUGE, ("R1", "R7")), "riga_taught": ("R4",), "tumor": ("R5",)}
# Groups that several settings have, so that results can be pooled over settings.
SHARED_GROUPS = ("all", "no_failed", "core")

BOOT_COUNT = 2000
BOOT_SEED = 20261222
BLOCK = 50              # resamples at a time
RUN_NAME = re.compile(r"(?:(?P<teacher>R\d|utrecht|singapore|ge3t)__)?(?P<arch>\w+?)__s(?P<seed>\d+)\.npz")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pick(report, *names):
    return {name: report[name] for name in names}


def save_npz(path, **arrays):
    """Write an archive in one step, so that an interrupted run leaves no broken file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as file:
        np.savez_compressed(file, **arrays)
    os.replace(file.name, path)


def list_runs(folder):
    """The trained models in runs/<folder> as (model, seed, path of the predictions), sorted by model and seed."""
    runs = []
    for path in sorted((ROOT / "runs" / folder).glob("*.npz")):
        name = RUN_NAME.fullmatch(path.name)
        model = f"{name['teacher']}/{name['arch']}" if name["teacher"] else name["arch"]
        runs.append((model, int(name["seed"]), path))
    if not runs:
        raise FileNotFoundError(f"no predictions in runs/{folder}")
    return runs


def structures(setting):
    return ("lesion",) if setting in SKIN else STRUCTURES


def load_setting(setting):
    """The raters, masks and models of one setting, for eyes and skin lesions.

    Returns the names of the raters, their masks packed to bits as (image, rater, structure, height, width / 8), the runs, and the
    positions of the images among the predictions. Skin models are named loss/architecture.
    """
    if setting in SKIN:
        with np.load(ROOT / "data/skin_outlines.npz") as z:
            tools = [z["tools"].tolist().index(tool) for tool in SKIN[setting]]
            both = z["drawn"][:, tools].all(axis=1)
            masks, images = z["masks"][both][:, tools, None], z["images"][both]
        runs = [(f"{loss}/{model}", seed, path) for loss in SKIN_LOSSES for model, seed, path in list_runs(f"skin_{loss}")]
        return list(SKIN[setting]), masks, runs, images
    with np.load(ROOT / "data" / f"{EYES[setting]}_outlines.npz") as z:
        masks = z["masks"]
        return z["raters"].tolist(), masks, list_runs(setting), np.arange(len(masks))


def load_predictions(runs, images):
    """The predicted masks of all runs, packed to bits, as (image, run, structure, height, width / 8)."""
    masks = []
    for _, _, path in runs:
        with np.load(path) as z:
            masks.append(np.packbits(z["logits"][images] >= 0, axis=-1))
    return np.stack(masks, axis=1)


def load_outlines(path, case):
    """The masks of all raters in one scan, as (rater, slice, height, width)."""
    with np.load(path) as z:
        return unpack(z[case])


def load_voxels(path, case):
    """The likeliest voxels of one scan as flat places, and their logits. The predicted mask holds those with logits from zero up."""
    with np.load(path) as z:
        return z[f"{case}__voxels"], z[f"{case}__logits"]


def unpack(masks):
    return np.unpackbits(masks, axis=-1).view(bool)


def majority(masks):
    """The pixels that at least half of the raters mark, from (rater, height, width) masks."""
    return 2 * masks.sum(axis=0, dtype=np.uint8) >= len(masks)


def member_groups(setting, models, raters):
    """Which models and raters each group holds, as {name: (models, raters)} of boolean masks.

    no_failed leaves out the U-Net trained from scratch. core also leaves out the raters whose cups or
    tumors differ most in size from the others', and the models that these raters taught.
    """
    models, raters = np.asarray(models), np.asarray(raters)
    everyone = np.ones(len(raters), dtype=bool)
    healthy = np.array([m.split("/")[-1] != "unet_scratch" for m in models])
    groups = {"all": (np.ones(len(models), dtype=bool), everyone), "no_failed": (healthy, everyone)}
    if setting in EXTREME_RATERS:
        taught_by_them = np.array([m.split("/")[0] in EXTREME_RATERS[setting] for m in models])
        groups["core"] = (healthy & ~taught_by_them, ~np.isin(raters, EXTREME_RATERS[setting]))
    if setting == "riga":
        groups["taught_architectures"] = (np.isin(models, TAUGHT_ARCHITECTURES), everyone)
    if setting in TAUGHT_BY_ONE:
        for teacher in raters:
            groups[f"taught_{teacher}"] = (np.char.startswith(models, f"{teacher}/"), everyone)
    if setting == "tumor":
        groups["two_architectures"] = (np.array([m.split("/")[-1] in ("segformer_b0", "unet_r34") for m in models]), everyone)
    return {name: (m, r) for name, (m, r) in groups.items() if m.sum() >= 2}


def shared_groups(setting, models, raters):
    """The groups of member_groups that several settings have."""
    return {name: members for name, members in member_groups(setting, models, raters).items() if name in SHARED_GROUPS}


def bootstrap_weights(n, run_models):
    """How often every image and every training run is drawn in each resample. Runs are resampled within their model."""
    rng = np.random.default_rng(BOOT_SEED)
    cases = rng.multinomial(n, np.full(n, 1 / n), size=BOOT_COUNT)
    seeds = np.empty((BOOT_COUNT, len(run_models)), dtype=int)
    for model in np.unique(run_models):
        keep = run_models == model
        count = keep.sum()
        seeds[:, keep] = rng.multinomial(count, np.full(count, 1 / count), size=BOOT_COUNT)
    return cases, seeds


def equal_weights(data):
    return np.ones((1, len(data["resized"]))), np.ones((1, len(data["run_models"])))


def blocks(weights, size=BLOCK):
    """The same weights a few resamples at a time."""
    return [[w[first:first + size] for w in weights] for first in range(0, len(weights[0]), size)]


def interval(values):
    """The 95% percentile interval of the finite values."""
    finite = values[np.isfinite(values)]
    return np.percentile(finite, [2.5, 97.5]).tolist() if finite.size else None


def model_index(names):
    """The sorted names of the models, and the position of the model of every run among them."""
    return np.unique(names, return_inverse=True)


def mean_table(scores, run_models):
    """Mean Dice in points as (model, ...), over all images and training runs."""
    return planar.weighted_tables(scores, run_models, np.ones((1, len(scores))), np.ones((1, len(run_models))))[0] * 100


def main_runs(models):
    """Which runs most analyses use: all on the eye, and on the skin those trained with binary cross-entropy alone."""
    return ~np.char.startswith(models, "bce_dice/")
