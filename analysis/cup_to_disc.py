"""Does an optic cup that is resized to a new rater also give a cup-to-disc ratio closer to this rater's?

The vertical cup-to-disc ratio is the height of the cup over the height of the disc in the same photograph. The kept
model, the images that the new rater outlines and the size factor are those of the changed predictions, where Dice alone
sets the factor. Only the cup is resized. The disc is the one that the same trained model draws.
"""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from analysis import common, few_images, predictions
from redraw import law, planar
from redraw.levels import GRID, level_cutoffs, size_order

SETTINGS = tuple(common.EYES)
SIZES = (5, 10)             # images that the new rater outlines


def score_path(setting):
    return common.SCORES / "cup_to_disc" / f"{setting}.npz"


def heights(mask):
    """Height of a mask in pixels, from its first to its last row. The last two axes are row and column."""
    rows = mask.any(axis=-1)
    return np.where(rows.any(axis=-1), rows.shape[-1] - rows.argmax(axis=-1) - rows[..., ::-1].argmax(axis=-1), 0)


def heights_at_every_size(mask):
    """Height of an output resized by every factor of the grid."""
    order = size_order(mask)
    if order is None:
        return np.zeros(len(GRID), dtype=int)
    cutoffs, _ = level_cutoffs(order, mask.sum(), np.exp(GRID))
    # A row belongs to the output as soon as its first pixel does.
    return heights((order.min(axis=1)[None] <= cutoffs[:, None])[..., None])


def score(setting):
    """Heights of all cups and discs of one setting."""
    _, masks, runs, images = common.load_setting(setting)
    outputs = common.load_predictions(runs, images)
    disc, cup = (common.STRUCTURES.index(name) for name in ("disc", "cup"))

    def one(i):
        return np.stack([heights_at_every_size(mask) for mask in common.unpack(outputs[i, :, cup])]), heights(common.unpack(outputs[i, :, disc]))

    with ThreadPoolExecutor(common.WORKERS) as pool:
        cups, discs = (np.stack(x).astype(np.uint16) for x in zip(*pool.map(one, range(len(images)))))
    of_raters = np.stack([heights(common.unpack(image)) for image in masks]).astype(np.uint16)
    common.save_npz(score_path(setting), cups=cups, discs=discs, rater_cups=of_raters[..., cup], rater_discs=of_raters[..., disc])


def ratios(cups, discs):
    """Cup-to-disc ratios, 0 where there is no cup or no disc."""
    return np.divide(cups, discs, out=np.zeros(np.broadcast_shapes(cups.shape, discs.shape)), where=discs > 0)


def summarize_setting(setting):
    """Mean absolute error of the ratio over raters and draws, and its change against the kept model as it is on the same images."""
    data = predictions.load(setting, "cup")
    with np.load(score_path(setting)) as z:
        of_models = ratios(z["cups"].astype(float), z["discs"][..., None].astype(float))[:, None]       # image, 1, run, size
        of_raters = ratios(z["rater_cups"].astype(float), z["rater_discs"].astype(float))
    error, run_models = np.abs(of_models - of_raters[:, :, None, None]), data["run_models"]
    first, pairs = few_images.available_references(data)
    longest, tested = (max(sizes) for sizes in few_images.subset_sizes(len(error)))
    weights = [w[:few_images.SUBSET_BOOT_COUNT] for w in common.bootstrap_weights(len(error), run_models)]

    def follow(some, images):
        """Errors of the kept model as (replicate, rater): as it is and resized by all images, and with a size axis for few images,
        those of the resized and of the unchanged model."""
        kept = planar.weighted_tables(first.astype(np.float64), run_models, *some)[..., pairs[:, 0]].argmax(axis=1)
        tables = law.fitted_scores(data["resized"], law.AS_DRAWN, run_models, *some, images, SIZES, measured=error)
        of_kept = lambda t: np.take_along_axis(t[..., pairs[:, 1]], kept.reshape(len(kept), *[1] * (t.ndim - 2), len(pairs)), axis=-2)[..., 0, :]
        native, everyone, few, few_native = map(of_kept, tables)
        return native, everyone, few.mean(axis=2), few_native.mean(axis=2)

    native, everyone, few, few_native = follow(common.equal_weights(data), few_images.subset_order(len(error), longest)[None])
    # Every resample of the images comes with its own choices of the outlined ones.
    samples = [follow(block[:2], block[2]) for block in common.blocks((*weights, few_images.resampled_subsets(weights[0], tested)))]
    changes = np.concatenate([sample[2] - sample[3] for sample in samples]).mean(axis=-1)
    a, b = np.triu_indices(of_raters.shape[1], 1)
    return {"between_two_raters": np.abs(of_raters[:, a] - of_raters[:, b]).mean(),
            "error": {"as_drawn": {"mean": native.mean()}, "all_images": {"mean": everyone.mean()},
                      **{str(size): {"mean": few[0, i].mean()} for i, size in enumerate(SIZES)}},
            "change_of_error": {str(size): {"mean": (few - few_native)[0, i].mean(), "ci95": common.interval(changes[:, i])}
                                for i, size in enumerate(SIZES)}}


def summarize():
    with ProcessPoolExecutor(common.WORKERS) as pool:
        return {"cup_to_disc": {"settings": dict(zip(common.EYES, pool.map(summarize_setting, common.EYES)))}}
