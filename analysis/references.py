"""Redraw the outlines of every rater toward every other one, and measure how much each step moves the gaps between models."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from analysis import common
from redraw import planar

# The control switches as many disputed pixels as size and position together, picked at random.
REPORTED = (*planar.METHODS, "random_pixels")
# Raters and models of the two examples in Figure 1. The models of RIGA+ each learned from one of the two raters.
EXAMPLES = {"refuge": (("R1", "R7"), ("segformer_b0", "fpn_convnext")), "riga_taught": (("R2", "R5"), ("R2/segformer_b0", "R5/segformer_b0"))}


def score_path(setting, structure):
    return common.SCORES / "references" / f"{setting}__{structure}.npz"


def score(setting):
    """Dice of every model against every rater and every redraw, image by image."""
    raters, masks, runs, images = common.load_setting(setting)
    predictions = common.load_predictions(runs, images)
    pairs = planar.ordered_pairs(len(raters))
    for j, structure in enumerate(common.structures(setting)):
        def one(i):
            outlines = common.unpack(masks[i, :, j])
            scores = planar.score_image(common.unpack(predictions[i, :, j]), outlines, pairs)
            return *scores, outlines.sum(axis=(1, 2)), common.majority(outlines).sum()

        with ThreadPoolExecutor(common.WORKERS) as pool:
            native, redrawn, agreement, redrawn_areas, prediction_areas, areas, vote = map(np.stack, zip(*pool.map(one, range(len(images)))))
        common.save_npz(score_path(setting, structure), raters=raters, models=[run[0] for run in runs], seeds=[run[1] for run in runs],
                        pairs=pairs, native=native, redrawn=redrawn, agreement=agreement, redrawn_areas=redrawn_areas,
                        prediction_areas=prediction_areas, reference_areas=areas, majority_areas=vote)


def disputed(data):
    """Pixels on which two raters disagree, as drawn and after every redraw, as (image, 1 + method, pair)."""
    a, b = data["pairs"].T
    areas = np.concatenate((data["reference_areas"][:, None, a], data["redrawn_areas"]), axis=1)
    return planar.disputed_pixels(data["agreement"], areas, data["reference_areas"][:, None, b])


def with_random_control(data):
    """The scores against the redraws, with the random control as a last method."""
    counts = disputed(data)
    control = planar.random_correction(data["native"], counts[:, 0], counts[:, 1 + planar.METHODS.index("size_position")],
                                       data["reference_areas"], data["prediction_areas"], data["pairs"])
    return np.concatenate((data["redrawn"], control[:, :, None].astype(np.float32)), axis=2)


def left_pct(share_pct):
    """How large the typical change that a step leaves is, in percent of the whole, from the share of squares that it reproduces."""
    return 100 * np.sqrt(np.maximum(1 - np.asarray(share_pct) / 100, 0))


def gaps_of_pairs(native, drawn, pairs, models, raters):
    """Changes of the scores between raters, as drawn (..., pair, model) and after every redraw (..., method, pair, model)."""
    a, b = pairs[raters[pairs].all(axis=1)].T
    start = native[..., models, :][..., a].swapaxes(-1, -2)
    kept = drawn[..., models, :, :][..., raters[pairs].all(axis=1)]
    return native[..., models, :][..., b].swapaxes(-1, -2) - start, np.moveaxis(kept, -3, -1) - start[..., None, :, :]


def shares(whole, parts):
    """Share of the squared changes of all gaps that every redraw reproduces, in percent.

    The sum of squared differences over all pairs of models is the number of models times the sum of squared
    deviations from their mean.
    """
    squares = lambda x: np.square(x - x.mean(axis=-1, keepdims=True)).sum(axis=(-2, -1))
    total = squares(whole)[..., None]
    return 100 * (1 - np.divide(squares(whole[..., None, :, :] - parts), total, out=np.full(parts.shape[:-2], np.nan), where=total != 0))


def gap_report(scores, run_models, n_raters, pairs, groups, methods=REPORTED):
    """What every redraw reproduces of the changes of the gaps, with intervals for size and position."""
    split = lambda table: (table[..., :n_raters], table[..., n_raters:].reshape(*table.shape[:-1], len(methods), len(pairs)))
    native, drawn = split(common.mean_table(scores, run_models))
    report = {}
    for group, (models, raters) in groups.items():
        whole, parts = gaps_of_pairs(native, drawn, pairs, models, raters)
        u, v = np.triu_indices(models.sum(), k=1)
        gap = lambda x: (x[:, u] - x[:, v]).ravel()
        report[group] = {method: {"share_pct": planar.share_pct(gap(whole), gap(part))} for method, part in zip(methods, parts)}
        report[group]["size_position"]["actual_rms_pp"] = float(planar.rms(gap(whole)))

    cases, seeds = common.bootstrap_weights(len(scores), run_models)
    samples = {group: [] for group in groups}
    for first in range(0, common.BOOT_COUNT, 64):
        block = slice(first, first + 64)
        tables = split(planar.weighted_tables(scores.astype(np.float64), run_models, cases[block], seeds[block]) * 100)
        for group, members in groups.items():
            samples[group].append(shares(*gaps_of_pairs(*tables, pairs, *members)))
    matched, control = methods.index("size_position"), methods.index("random_pixels")
    for group, blocks in samples.items():
        left = left_pct(np.concatenate(blocks))
        report[group]["size_position"].update(
            left_pct=float(left_pct(report[group]["size_position"]["share_pct"])), left_ci95_pct=common.interval(left[:, matched]),
            left_less_than_random_ci95_pct=common.interval(left[:, control] - left[:, matched]))
    return report


def load(setting, structure):
    with np.load(score_path(setting, structure)) as z:
        return {name: z[name] for name in z.files}


def example_gaps(data, raters, models):
    """The gap between two models in every image, in points, on the way from one rater to another.

    Returns (image, 4): under the first rater, under the shape of the second with the size and position of the first, under the
    shape of the first with the size and position of the second, and under the second.
    """
    a, b = (data["raters"].tolist().index(r) for r in raters)
    pairs = [tuple(pair) for pair in data["pairs"].tolist()]
    there, back = pairs.index((a, b)), pairs.index((b, a))
    native, moved = data["native"].astype(float), data["redrawn"][:, :, planar.METHODS.index("size_position")].astype(float)
    scores = np.stack([native[:, :, a], moved[:, :, back], moved[:, :, there], native[:, :, b]], axis=-1)
    first, second = (scores[:, data["models"] == model].mean(axis=1) for model in models)
    return 100 * (first - second)


def summarize_example(setting):
    """The mean gap between the two models under the first rater, after the change of size and position, and under the second rater."""
    raters, models = EXAMPLES[setting]
    return {"raters": raters, "models": models, "gap_pp": example_gaps(load(setting, "cup"), raters, models).mean(axis=0)[[0, 2, 3]]}


def flat(data, redrawn, runs=slice(None)):
    """Dice against the raters and the redraws side by side, as (image, run, reference)."""
    return np.concatenate((data["native"][:, runs], redrawn[:, runs].reshape(len(redrawn), -1, redrawn.shape[2] * redrawn.shape[3])), axis=2)


def summarize_eyes(setting, structure):
    data = load(setting, structure)
    models, run_models = common.model_index(data["models"])
    raters = data["raters"]
    groups = common.shared_groups(setting, models, raters)
    vote = data["majority_areas"].sum()
    totals = data["prediction_areas"].sum(axis=0)
    model_sizes = np.array([totals[run_models == i].mean() for i in range(len(models))]) / vote
    rater_sizes = data["reference_areas"].sum(axis=0) / vote
    names = lambda values, sizes, keep: dict(zip(values[keep].tolist(), sizes[keep].tolist()))
    empty = (data["prediction_areas"] == 0).sum(axis=0)
    return {
        "images": len(data["native"]), "models": models.tolist(), "raters": raters.tolist(),
        "empty_predictions": {model: empty[run_models == i].tolist() for i, model in enumerate(models)},
        "gaps": gap_report(flat(data, with_random_control(data)), run_models, len(raters), data["pairs"], groups),
        "spread": {group: {"model_sizes": names(models, model_sizes, m), "rater_sizes": names(raters, rater_sizes, r)}
                   for group, (m, r) in groups.items()},
    }


FILLS_THE_IMAGE = .9        # share of the image


def summarize_skin(setting):
    """The same for two ways to outline a skin lesion, and once more without the images that an outline almost fills."""
    data = load(setting, "lesion")
    raters, pairs, redrawn = data["raters"], data["pairs"], with_random_control(data)
    fills = data["reference_areas"] > FILLS_THE_IMAGE * 256**2
    report = {"images": len(data["native"]), "batches": {}}
    for loss in common.SKIN_LOSSES:
        runs = np.char.startswith(data["models"], f"{loss}/")
        models, run_models = common.model_index(data["models"][runs])
        groups = common.shared_groups(setting, models, raters)
        scores = flat(data, redrawn, runs)
        report["batches"][loss] = {"gaps": gap_report(scores, run_models, 2, pairs, groups)}
        if loss == "bce":
            some = gap_report(scores[~fills.any(axis=1)], run_models, 2, pairs, groups)
            report["without_full_images"] = {"outlines_left_out": dict(zip(raters.tolist(), fills.sum(axis=0).tolist())),
                                             "left_pct": {group: {"size_position": x["size_position"]["left_pct"]} for group, x in some.items()}}
    return report


def summarize():
    return {"reference_change": {"settings": {s: {t: summarize_eyes(s, t) for t in common.STRUCTURES} for s in common.EYES}},
            "skin_reference_change": {"pairs": {s.removeprefix("skin_"): summarize_skin(s) for s in common.SKIN}},
            "examples": {setting: summarize_example(setting) for setting in EXAMPLES}}
