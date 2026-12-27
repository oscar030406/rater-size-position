"""Give the predictions another size, position or shape, and suit the output of one model to a new rater.

Every block takes the scores of one setting as ``load`` returns them, the groups of models and raters to report, and
the weights of the bootstrap. Other data can use the blocks if their scores have the same names and axes.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from analysis import common, few_images, one_factor
from redraw import law, planar
from redraw.levels import GRID, others_vote

SETTINGS = {**dict.fromkeys(common.EYES, common.STRUCTURES), **dict.fromkeys(common.SKIN, ("lesion",))}
# Where the models of a setting learned, if its images come from another camera or data set.
TRAINED_ON = {"refuge": "refuge_source", "chaksu_to_refuge": "chaksu", "refuge_to_chaksu": "refuge_source"}
CANVAS = 256**2                             # pixels of an image


# ---------- scores of every image ----------

def score_path(setting, structure):
    return common.SCORES / "predictions" / f"{setting}__{structure}.npz"


def score_run(path, images, j, packed, shared):
    """Scores of one trained model on all images, as {name: (image, rater, ...)}, and the shift for every rater."""
    with np.load(path) as z:
        logits = z["logits"][images, j]
    rows, levels, offsets, factors = [], [], [], np.exp(GRID)
    for values, bits, shared_bits in zip(logits, packed, shared):
        mask, outlines, common_outline = values >= 0, common.unpack(bits), common.unpack(shared_bits)
        level = law.size_levels(mask)
        at_common = planar.redraw(mask, common_outline, "size_position") if mask.any() else mask
        rows.append({
            "prediction_areas": np.count_nonzero(mask),
            "votes": [law.dice(mask, vote) for vote in others_vote(outlines)],
            "resized": [law.dice_at_sizes(*level, np.nonzero(outline)) for outline in outlines],
            "ranked": law.dice_at_sizes_by_rank(values.ravel(), mask.ravel(), outlines.reshape(len(outlines), -1), factors),
            "cut_dice": law.dice_at_cuts(values, outlines),
            "common_size_position": [law.dice(at_common, outline) for outline in outlines],
            "rater_size_position": [law.matched_dice(mask, outline) for outline in outlines],
            "rater_size_position_in_proportion": [law.matched_dice_in_proportion(mask, outline) for outline in outlines],
            "common_dice": law.dice(mask, common_outline),
            "common_matched": law.dice(at_common, common_outline),
            "common_in_proportion": law.matched_dice_in_proportion(mask, common_outline)})
        levels.append(level)
        offsets.append([law.center(outline) - law.center(mask) for outline in outlines])
    shifts = law.common_step(np.swapaxes(offsets, 0, 1))
    moved = [[law.dice_at_sizes(*level, np.nonzero(outline), shift) for outline, shift in zip(common.unpack(bits), shifts)]
             for level, bits in zip(levels, packed)]
    return {**{name: np.array([row[name] for row in rows]) for name in rows[0]}, "moved": np.array(moved), "shifts": shifts}


def runs_by_seed(run_models, seeds):
    """The runs that share a seed, as (seed, model) positions."""
    return np.array([[np.flatnonzero((run_models == m) & (seeds == s))[0] for m in np.unique(run_models)] for s in np.unique(seeds)])


def swap_pairs(models, setting):
    """Ordered pairs of models. Where models had different teachers, both of a pair share an architecture."""
    pairs = planar.ordered_pairs(len(models))
    if setting not in common.TAUGHT_BY_ONE:
        return pairs
    architectures = np.array([name.split("/")[-1] for name in models])
    return pairs[architectures[pairs[:, 0]] == architectures[pairs[:, 1]]]


SWAPS = ("size_position", "shape")          # what one model borrows from another
AS_BORROWED = [planar.METHODS.index(method) for method in SWAPS]


def score_swaps(outputs, bits, runs, pairs):
    """Let every output of one image borrow from that of another model, and score it against every rater.

    This is the change of references with the parts of raters and models exchanged.
    """
    outputs, outlines = common.unpack(outputs), common.unpack(bits)
    _, swapped, agreement, areas, _ = zip(*(planar.score_image(outlines, outputs[some], pairs) for some in runs))
    size_position = AS_BORROWED[0]
    return np.array(swapped)[:, :, AS_BORROWED], np.array(agreement)[:, [0, 1 + size_position]], np.array(areas)[:, size_position]


def score(setting):
    """Score every model against every rater after each change of its outputs. Skin models are those trained with cross-entropy."""
    raters, masks, runs, images = common.load_setting(setting)
    runs = [run for run in runs if setting not in common.SKIN or run[0].startswith("bce/")]
    models, run_models = common.model_index([run[0] for run in runs])
    seeds = np.array([run[1] for run in runs])
    predictions = common.load_predictions(runs, images)
    pairs, by_seed = swap_pairs(models, setting), runs_by_seed(run_models, seeds)
    with ProcessPoolExecutor(common.WORKERS) as pool:
        for j, structure in enumerate(common.structures(setting)):
            packed = masks[:, :, j]
            # On skin the first way to outline is the common reference.
            shared = packed[:, 0] if setting in common.SKIN else np.stack([np.packbits(common.majority(common.unpack(x)), axis=-1) for x in packed])
            found = list(pool.map(partial(score_run, images=images, j=j, packed=packed, shared=shared), [run[2] for run in runs]))
            by_size = {name: np.stack([run[name] for run in found], axis=2) for name in ("resized", "ranked", "cut_dice", "moved")}
            single = {name: np.stack([run[name] for run in found], axis=1) for name in found[0] if name not in by_size}
            rows = pool.map(partial(score_swaps, runs=by_seed, pairs=pairs), predictions[:, :, j], packed, chunksize=4)
            swapped, agreement, areas = map(np.stack, zip(*rows))
            common.save_npz(score_path(setting, structure), raters=raters, models=models[run_models], seeds=seeds,
                            reference_areas=np.bitwise_count(packed).sum(axis=(-2, -1), dtype=np.int64),
                            common_areas=np.bitwise_count(shared).sum(axis=(-2, -1), dtype=np.int64),
                            **{name: x.astype(np.float32) if x.dtype.kind == "f" else x for name, x in {**by_size, **single}.items()},
                            swapped=swapped, swap_agreement=agreement, swap_areas=areas)


def load(setting, structure):
    """The scores of one setting, with the names of the models, the model of every run and the scores as drawn.

    The arrays have the axes image, rater, run and size of GRID (``resized``, ``ranked``, ``moved``) or cut of the
    logits (``cut_dice``), or else image, run and rater. ``votes`` is the Dice with the majority vote of all raters but
    one, for each of them, and ``shifts`` holds (rater, run, axis).
    """
    with np.load(score_path(setting, structure)) as z:
        data = {**{name: z[name] for name in z.files}, "setting": setting}
    data["names"], data["run_models"] = common.model_index(data["models"])
    data["as_drawn"] = data["resized"][..., law.AS_DRAWN].swapaxes(1, 2)
    return data


# ---------- every image takes the size and position of a reference ----------

VERSIONS = {
    "as_drawn": ("rank_agreement_tau", "loss_mean_pp", "loss_max_pp", "loss_max_ci95_pp", "scores_pct"),
    "common_size_position": ("rank_agreement_tau", "loss_max_pp"),
    "rater_size_position": ("gap_rms_pp", "rank_agreement_tau", "loss_max_pp", "loss_max_ci95_pp", "dice_loss_mean_pp",
                            "dice_loss_max_pp", "scores_pct"),
    "rater_size_position_in_proportion": ("loss_max_pp",)}


def changed_predictions(data, groups, weights, versions=VERSIONS):
    """What is left of the differences between raters after every prediction is changed.

    ``versions`` names arrays of ``data`` and what to report of each. ``loss`` is what a rater loses who keeps the first
    model of another one, both by the scores of the version. ``dice_loss`` keeps the same model but counts what it loses
    in Dice as drawn. ``left`` is the change of the gaps between models compared with that of the outputs as drawn.
    """
    scores = np.stack([data[name] for name in versions], axis=2).astype(np.float64)
    # Version, replicate, model, rater.
    tables = lambda *some: 100 * planar.weighted_tables(scores, data["run_models"], *some).transpose(2, 0, 1, 3)
    point = tables(*common.equal_weights(data))
    boot = np.concatenate([tables(*block) for block in common.blocks(weights, 200)], axis=1)
    report = {}
    for group, (m, r) in groups.items():
        t, b = (x[:, :, m][..., r] for x in (point, boot))
        report[group] = {}
        for (version, wanted), table, resampled in zip(versions.items(), t, b):
            lost, dice_lost = law.losses_between_raters(table), law.losses_between_raters(t[0], table)
            left = lambda x, whole: 100 * law.gap_change(x) / law.gap_change(whole)
            values = {
                "gap_rms_pp": lambda: law.gap_size(table)[0], "rank_agreement_tau": lambda: law.rank_agreement(table)[0],
                "loss_mean_pp": lost.mean, "loss_max_pp": lost.max,
                "loss_max_ci95_pp": lambda: common.interval(law.losses_between_raters(resampled).max(axis=-1)),
                "dice_loss_mean_pp": dice_lost.mean, "dice_loss_max_pp": dice_lost.max,
                "left_pct": lambda: left(table, t[0])[0], "left_ci95_pct": lambda: common.interval(left(resampled, b[0])),
                "stretch_pct": lambda: law.stretch_share(table)[0], "stretch_ci95_pct": lambda: common.interval(law.stretch_share(resampled)),
                "scores_pct": lambda: {model: dict(zip(data["raters"][r].tolist(), row))
                                       for model, row in zip(data["names"][m].tolist(), table[0].tolist())}}
            report[group][version] = {name: values[name]() for name in wanted if name != "scores_pct" or group == "all"}
    return report


def swapped_predictions(data, groups, weights):
    """How much of the change between raters is left when one model of a pair borrows from the other.

    The random control gives the first model the other's label on as many of the pixels on which they disagree as
    borrowing size and position settles. Runs are resampled by seed, which a pair shares.
    """
    runs, pairs = runs_by_seed(data["run_models"], data["seeds"]), swap_pairs(data["names"], data["setting"])
    n, seeds, models = len(data["resized"]), *runs.shape
    raters, (a, b) = len(data["raters"]), pairs.T
    native = data["as_drawn"][:, runs].swapaxes(2, 3)                                  # image, seed, rater, model
    # The change of references, with models in place of raters and raters in place of runs.
    rows = lambda x: x.reshape(n * seeds, *x.shape[2:])
    drawn, borrowed, agreement = rows(data["prediction_areas"][:, runs]), rows(data["swap_areas"]), rows(data["swap_agreement"])
    before, after = (planar.disputed_pixels(agreement[:, k], areas, drawn[:, b]) for k, areas in enumerate((drawn[:, a], borrowed)))
    control = planar.random_correction(rows(native), before, after, drawn, np.repeat(data["reference_areas"], seeds, axis=0), pairs)
    methods = (*SWAPS, "random_pixels")
    swapped = np.concatenate((data["swapped"], control.reshape(n, seeds, raters, 1, len(pairs))), axis=3)
    scores = np.concatenate((native.reshape(n, seeds, -1), swapped.reshape(n, seeds, -1)), axis=2).astype(np.float64)

    def tables(*some):
        means = planar.weighted_tables(scores, np.zeros(seeds, dtype=int), *some)[:, 0]
        return means[:, :raters * models].reshape(-1, raters, models), means[:, raters * models:].reshape(-1, raters, len(methods), len(pairs))

    point = tables(np.ones((1, n)), np.ones((1, seeds)))
    boot = [np.concatenate(x) for x in zip(*(tables(*block) for block in common.blocks(common.bootstrap_weights(n, np.zeros(seeds, dtype=int)))))]
    report = {}
    for group, (m, r) in groups.items():
        some = m[pairs].all(axis=1)
        if some.any():
            left, resampled = (law.left_after_swaps(whole[:, r], parts[:, r][..., some], pairs[some]) for whole, parts in (point, boot))
            report[group] = {"borrowed": {method: {"left_pct": left[0, k]} for k, method in enumerate(methods)}}
            report[group]["borrowed"]["size_position"]["left_ci95_pct"] = common.interval(resampled[:, 0])
    return report


def matched_scores(data, groups):
    """Scores of the models against the common reference as they are, and at its size and position.

    An empty output scores 0 either way. The size of a model is its total area over that of the reference.
    """
    empty = data["prediction_areas"] == 0
    sizes = np.log(np.maximum(data["prediction_areas"].sum(axis=0), 1) / data["common_areas"].sum())
    models = {}
    for i, name in enumerate(data["names"].tolist()):
        runs = data["run_models"] == i
        mean = lambda scores, where=slice(None): 100 * scores[:, runs][where].mean(dtype=np.float64)
        models[name] = {"dice_pct": mean(data["common_dice"]), "matched_dice_pct": mean(data["common_matched"]), "empty_pct": mean(empty),
                        "size_relative_to_reference": np.exp(sizes[runs].mean()),
                         "matched_dice_of_drawn_pct": mean(data["common_matched"], ~empty[:, runs])}
        if "common_in_proportion" in data:
            models[name]["matched_in_proportion_pct"] = mean(data["common_in_proportion"])
    return {group: {"models": {name: models[name] for name in data["names"][m].tolist()}} for group, (m, _) in groups.items()}


# ---------- the model in use before a new rater draws ----------

def ladder(data, groups):
    """Scores of the kept model once its outputs share more with the new rater: one size, one shift, and then the size and position in every image."""
    first, pairs = few_images.available_references(data)
    kept = np.empty(len(data["raters"]), dtype=int)
    kept[pairs[:, 1]] = common.mean_table(first, data["run_models"]).argmax(axis=0)[pairs[:, 0]]
    rungs = np.empty((len(kept), 4))
    for r, model in enumerate(kept):
        runs = data["run_models"] == model
        best = lambda curves: curves[:, r, runs].mean(axis=0, dtype=np.float64).max(axis=-1).mean()
        rungs[r] = [100 * data["as_drawn"][:, runs, r].mean(dtype=np.float64), 100 * best(data["resized"]), 100 * best(data["moved"]),
                    100 * data["rater_size_position"][:, runs, r].mean(dtype=np.float64)]
    report = {}
    for group, (m, r) in groups.items():
        if m[kept[r]].all():
            means = rungs[r].mean(axis=0)
            gains = dict(zip(("one_size", "one_size_and_shift", "every_image"), np.diff(means)))
            report[group] = {"score_pct": {"as_drawn": means[0], "every_image": means[-1]},
                             "gain_of_rung": {name: {"mean_pp": x} for name, x in gains.items()}}
    return report


# ---------- all settings ----------

def scores_at_home(setting, structure, names):
    """Mean Dice of every model with the common reference on the data that they learned from, if these are other data."""
    if setting not in TRAINED_ON:
        return None
    with np.load(score_path(TRAINED_ON[setting], structure)) as z:
        scores = z["common_dice"].mean(axis=0, dtype=np.float64)
        return np.array([scores[z["models"] == name].mean() for name in names])


def shared_groups(data):
    """The groups that several settings have, and all groups of the setting."""
    every = common.member_groups(data["setting"], data["names"], data["raters"])
    return {group: every[group] for group in common.SHARED_GROUPS if group in every}, every


def summarize_one(setting, structure):
    """The report of one setting, and what the reports over all settings need of it."""
    data = load(setting, structure)
    groups, every = shared_groups(data)
    weights = common.bootstrap_weights(len(data["resized"]), data["run_models"])
    found = one_factor.one_factor(data, CANVAS)
    resized, cases = few_images.resized_for_a_rater(data, groups, weights, scores_at_home(setting, structure, data["names"]))
    report = {"changed_predictions": changed_predictions(data, groups, weights), "swapped_predictions": swapped_predictions(data, groups, weights),
              "matched_scores": matched_scores(data, groups), "kept_model_ladder": ladder(data, groups),
              "size_mismatch": one_factor.size_mismatch(found, data, groups, every), "gap_law": one_factor.gap_law(found, groups),
              "resized_for_a_rater": resized}
    if setting in common.TAUGHT_BY_ONE:
        report["lead_of_own_teacher"] = few_images.lead_of_own_teacher(data, groups)
    return report, (found, groups), cases


def summarize():
    jobs = [(setting, structure) for setting, structures in SETTINGS.items() for structure in structures]
    with ProcessPoolExecutor(common.WORKERS) as workers:
        parts = dict(zip(jobs, workers.map(summarize_one, *zip(*jobs))))
    settings = {setting: {structure: parts[setting, structure][0] for structure in structures} for setting, structures in SETTINGS.items()}
    return {"model_change": {"size_mismatch": one_factor.pooled_size_mismatch({job: part[1] for job, part in parts.items()}),
                             "gap_law": one_factor.pooled_gap_law(settings),
                             "settings": settings, "outcomes": few_images.pooled_outcomes({job: part[2] for job, part in parts.items()})}}
