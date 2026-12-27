"""Pancreatic tumors in CT, with models that each learned from one radiologist: changes of the outlines and of the predictions."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from analysis import common, few_images, law_checks, one_factor, predictions, references, steps, taught
from analysis.common import pick
from analysis.outlines import beside_the_circle
from analysis.sizes import size_products
from redraw import law, levels, planar, volume

SETTING = "tumor"
OUTLINES = "tumor_outlines.npz"


def score_path():
    return predictions.score_path(SETTING, SETTING)


def center(voxels, shape):
    """Mean place of a mask along every axis, from the flat places of its voxels. Undefined for an empty mask."""
    return np.array([axis.mean() for axis in np.unravel_index(voxels, shape)]) if len(voxels) else np.full(len(shape), np.nan)


def crop(voxels, shape, box):
    """A mask inside a box from the flat places of its voxels in the whole scan."""
    out = np.zeros([side.stop - side.start for side in box], dtype=bool)
    out[tuple(axis - side.start for axis, side in zip(np.unravel_index(voxels, shape), box))] = True
    return out


def draws_path():
    return score_path().with_name("tumor_draws.npz")


def score_draws(predicted, outlined, matched, pairs, rng):
    """Dice of every output with the first rater of every pair after single random picks of the control, as (draw, run, pair).

    ``matched`` holds the first raters with the size and position of the second. As many of the voxels on which two raters
    disagree are switched as this step settles.
    """
    drawn, tables = outlined.reshape(len(outlined), -1), []
    for (a, b), (voxels, _) in zip(pairs, matched):
        left = len(voxels) + np.count_nonzero(drawn[b]) - 2 * np.count_nonzero(drawn[b][voxels])
        settled = max(np.count_nonzero(drawn[a] != drawn[b]) - left, 0)
        tables.append(planar.random_draws(predicted, outlined[a], outlined[b], settled, steps.DRAWS, rng))
    return np.stack(tables, axis=2)


def score_case(outputs, outlines, pairs, factors, moves, shifts, rng):
    """Score one scan, as (run, rater) or (run, rater pair) unless noted otherwise.

    ``outputs`` holds the likeliest voxels of every run and their logits, and ``outlines`` the masks of the raters.
    ``factors`` and ``moves`` turn the first rater of every pair into the second in the typical patient, and
    ``shifts`` (rater, run, axis) move the outputs of every run to where every rater draws in the typical patient.
    """
    shape, everything = outlines.shape[1:], outlines.reshape(len(outlines), -1)
    marked = [voxels[logits >= 0] for voxels, logits in outputs]
    places = np.unravel_index(np.concatenate((*marked, *map(np.flatnonzero, everything))), shape)
    box = tuple(slice(axis.min(), axis.max() + 1) for axis in places)
    outlined = outlines[(slice(None), *box)]
    drawn, votes = outlined.reshape(len(outlined), -1), levels.others_vote(outlined)
    predicted = np.stack([crop(voxels, shape, box) for voxels in marked])
    flat = predicted.reshape(len(predicted), -1)
    raters, models = ([volume.Outline(mask) for mask in masks] for masks in (outlined, predicted))

    # The first rater of every pair with the size and position of the second, by growing, by scaling, and after the average step.
    matched = [volume.matched(raters[a], raters[b]) for a, b in pairs]
    scaled = [volume.rescaled(raters[a], raters[b]) for a, b in pairs]
    average = [volume.changed(raters[a], factor, step) for (a, _), factor, step in zip(pairs, factors, moves)]
    against = lambda redrawn: np.stack([volume.dice(flat, outline) for outline in redrawn], axis=1)
    as_drawn = lambda masks: against([(np.flatnonzero(mask), np.count_nonzero(mask)) for mask in masks])
    # Every output with the size and position of every rater, scored against this rater.
    fitted = lambda change: np.array([[volume.dice(drawn[[r]], change(model, rater))[0] for r, rater in enumerate(raters)] for model in models])
    volumes, sizes = np.array([rater.volume for rater in raters]), np.exp(levels.GRID)
    return {
        "native": as_drawn(outlined), "votes": as_drawn(votes), "matched": against(matched), "scaled": against(scaled), "average": against(average),
        # Dice of the two raters of every pair as drawn, and after each of the first two changes, as (outline, pair).
        "agreement": np.array([[volume.dice(drawn[[b]], outline)[0] for (_, b), outline in zip(pairs, some)]
                               for some in ([(np.flatnonzero(drawn[a]), volumes[a]) for a, _ in pairs], matched, scaled)]),
        "rater_size_position": fitted(volume.matched), "rater_size_position_in_proportion": fitted(volume.rescaled),
        # Rater, run, size.
        "resized": np.stack([volume.dice_at_volumes(model, drawn, sizes) for model in models], axis=1),
        "moved": np.stack([np.concatenate([volume.dice_at_volumes(model, drawn[[r]], sizes, shifts[r, u]) for r in range(len(drawn))])
                           for u, model in enumerate(models)], axis=1),
        "ranked": np.stack([law.dice_at_sizes_by_rank(logits, logits >= 0, everything[:, voxels], sizes, volumes)
                                            for voxels, logits in outputs], axis=1),
        "balls": np.array([volume.ball_dice(mask, beyond=True) for mask in outlined], dtype=np.float32),
        "draws": score_draws(predicted, outlined, matched, pairs, rng),
        "prediction_areas": np.array([model.volume for model in models]), "reference_areas": volumes}


def score():
    """Score every model on every scan. The areas are volumes in cubic millimeters."""
    path = common.ROOT / "data" / OUTLINES
    with np.load(path) as z:
        raters, cases = z["raters"], z["cases"].tolist()
    runs, pairs = common.list_runs(SETTING), planar.ordered_pairs(len(raters))

    def outputs_of(case):
        return [common.load_voxels(file, case) for _, _, file in runs]

    def measure(case):
        outlines = common.load_outlines(path, case)
        masks = [*map(np.flatnonzero, outlines), *(voxels[logits >= 0] for voxels, logits in outputs_of(case))]
        return np.array([len(voxels) for voxels in masks]), np.stack([center(voxels, outlines.shape[1:]) for voxels in masks])

    def one(i):
        rng = np.random.default_rng([common.BOOT_SEED, i])
        return score_case(outputs_of(cases[i]), common.load_outlines(path, cases[i]), pairs, *typical, shifts, rng)

    with ThreadPoolExecutor(common.WORKERS) as pool:
        volumes, centers = map(np.stack, zip(*pool.map(measure, cases)))
        typical = volume.typical_change(volumes[:, :len(raters)], centers[:, :len(raters)], pairs)
        shifts = volume.typical_step(centers[:, :len(raters), None] - centers[:, None, len(raters):])
        rows = list(pool.map(one, range(len(cases))))
    common.save_npz(draws_path(), draws=np.mean([row.pop("draws") for row in rows], axis=0))
    common.save_npz(score_path(), raters=raters, pairs=pairs, models=[run[0] for run in runs], seeds=[run[1] for run in runs], shifts=shifts,
                    **{name: np.stack([row[name] for row in rows]) for name in rows[0]})


def typical_sizes(data):
    """Log size of every model and of every rater in the typical patient.

    The size of an outline is its volume over the geometric mean of those that the raters drew in the same patient. The
    total volume, which measures size elsewhere, would let a few large tumors decide.
    """
    outputs, drawn = (np.log(np.where(x > 0, x, np.nan)) for x in (data["prediction_areas"], data["reference_areas"]))
    of_runs, of_raters = (law.median_without_gaps(x - drawn.mean(axis=1, keepdims=True)) for x in (outputs, drawn))
    return np.array([of_runs[data["run_models"] == i].mean() for i in range(len(data["names"]))]), of_raters


SHUFFLES, SHUFFLE_SEED = 2000, 0


def shuffled_names(data, groups):
    """The typical change when no rater has a habit: the names of the raters are shuffled within every patient.

    Returns the 95th percentile over the shuffles, and how many of them bring at least the actual change.
    """
    scores = np.stack([100 * data["native"][:, data["run_models"] == i].mean(axis=1, dtype=np.float64) for i in range(len(data["names"]))], axis=1)
    rng, report = np.random.default_rng(SHUFFLE_SEED), {}
    for group, (m, r) in groups.items():
        some = scores[:, m][..., r]
        shuffled = np.empty(SHUFFLES)
        for k in range(SHUFFLES):
            order = rng.random((len(some), 1, some.shape[2])).argsort(axis=2)
            shuffled[k] = law.gap_change(np.take_along_axis(some, order, axis=2).mean(axis=0))
        actual = law.gap_change(some.mean(axis=0))
        report[group] = {"shuffled_rms_pp": {"p95": np.percentile(shuffled, 95)},
                         "more_often_pct": 100 * (1 + (shuffled >= actual).sum()) / (1 + SHUFFLES)}
    return report


STEPS = ("size_position", "shape", "random_pixels")


def control(data, way):
    """Voxels on which two raters disagree before and after the first step, and the scores after as many random ones are switched."""
    first, second = (data["reference_areas"][:, x] for x in data["pairs"].T)
    after = data["agreement"][:, 1 + ("matched", "scaled").index(way)]
    disputed = planar.disputed_pixels(data["agreement"][:, 0], first, second), planar.disputed_pixels(after, second, second)
    scores = planar.random_correction(data["native"], *disputed, data["reference_areas"], data["prediction_areas"], data["pairs"])
    return disputed, scores.astype(np.float32)


def two_steps(data, groups, way):
    """How much of the changes of the gaps comes with size and position, how much with shape, and which reversals happen at which step.

    ``way`` is how an outline takes the size and position of another one: ``matched`` moves it by the same distance
    everywhere, which can fill a notch or cut off a bulge, and ``scaled`` keeps its proportions.
    """
    native, moved, pairs = data["native"], data[way], data["pairs"]
    order, (_, at_random) = pairs.tolist(), control(data, way)
    # The first rater with the size and position of the second is, for the reversed pair, the second with the shape of the first.
    redrawn = np.stack((moved, moved[..., [order.index([y, x]) for x, y in order]], at_random), axis=2)
    scores = np.concatenate((native, redrawn.reshape(*native.shape[:2], -1)), axis=2)
    gaps = references.gap_report(scores, data["run_models"], len(data["raters"]), pairs, groups, STEPS)
    average, reversals = steps.step_report(native, data["average"], moved, at_random, data["run_models"], pairs, groups)
    kept = (*steps.REVERSALS, "size_and_position", "random_pixels")
    return gaps, average, {group: steps.labeled(pick(counts, *kept)) for group, counts in reversals.items()}


def summarize_outlines(data, groups):
    """How the outlines of the raters change the gaps between the models, in all scans or in some of them."""
    of_models, of_raters = typical_sizes(data)
    table = common.mean_table(data["native"], data["run_models"])
    names, raters = data["names"], data["raters"]
    gaps, average, reversals = two_steps(data, groups, "matched")
    scaled_gaps, _, scaled_reversals = two_steps(data, groups, "scaled")
    by_total = size_products(data["native"], data["prediction_areas"], data["reference_areas"], data["run_models"], groups)
    by_median = {group: levels.size_product(table[m][:, r] / 100, np.exp(of_models[m]), np.exp(of_raters[r])) for group, (m, r) in groups.items()}
    sizes = lambda labels, logs, keep: dict(zip(labels[keep].tolist(), np.exp(logs[keep]).tolist()))
    return {
        "cases": len(data["native"]),
        "gaps_toward_the_larger_model": {group: law_checks.counted(*law_checks.moves(table[m][:, r], of_models[m], of_raters[r])[:2])
                                         for group, (m, r) in groups.items()},
        "gaps": {group: {"size_position": pick(x["size_position"], "share_pct", "left_pct", "left_ci95_pct", "left_less_than_random_ci95_pct"),
                         **{step: pick(x[step], "share_pct") for step in ("shape", "random_pixels")}} for group, x in gaps.items()},
        "spread": {group: {"model_sizes": sizes(names, of_models, m), "rater_sizes": sizes(raters, of_raters, r)}
                   for group, (m, r) in groups.items()},
        "average_step": {"gaps": {group: pick(x, "average") for group, x in average.items()}, "reversals": reversals},
        "coefficient": {"by_total_volume": {group: pick(x, "expected_rms_pp") for group, x in by_total.items()},
                        "by_median_volume": {group: pick(x, "expected_rms_pp", "actual_rms_pp") for group, x in by_median.items()}},
        "scaled_in_proportion": {
            "gaps": {group: {"size_position": pick(x["size_position"], "left_pct"), "random_pixels": pick(x["random_pixels"], "share_pct")}
                     for group, x in scaled_gaps.items()},
            "reversals": {group: pick(x, "clearly_reversed", "size_and_position") for group, x in scaled_reversals.items()}}}


def random_draws(data, groups):
    """How far single random picks of the control lie from the average over all picks."""
    disputed, at_random = control(data, "matched")
    with np.load(draws_path()) as z:
        single = np.stack([100 * z["draws"][:, data["run_models"] == m].mean(axis=1) for m in range(len(data["names"]))])
    found = steps.compare_draws(common.mean_table(data["native"], data["run_models"]), common.mean_table(at_random, data["run_models"]), single,
                                data["pairs"], groups)
    return {**steps.spread_of_draws(found), "shape_changes_more": steps.shape_changes_more(*disputed)}


def summarize_cases():
    """What the raters' outlines of all scans are like, from data/tumor_cases.json. Validation scans count as training."""
    cases = common.read_json(common.ROOT / "data/tumor_cases.json")
    ends = lambda values: [min(values), max(values)]
    report = {"slice_spacing_mm": ends([case["slice_spacing_mm"] for case in cases])}
    for name in ("training", "test"):
        some = [case for case in cases if (case["split"] == "test") == (name == "test")]
        report[name] = {"cases": len(some), "volume_cm3": ends([volume for case in some for volume in case["volumes_cm3"]]),
                        "farthest_mm": max(case["farthest_mm"] for case in some), "side_mm": some[0]["side_mm"],
                        "largest_change_of_dice_by_the_grid_pp": max(case["change_of_dice_by_the_grid_pp"] for case in some)}
    return report


VERSIONS = {"as_drawn": ("loss_mean_pp", "loss_max_pp", "scores_pct"), "rater_size_position": ("loss_max_pp", "dice_loss_mean_pp", "scores_pct"),
            "rater_size_position_in_proportion": ("scores_pct",)}
GAINS = {"resized": ("all_images", "few", "ci95"), "resized_by_probability": ("few", "ci95")}


def summarize():
    data = predictions.load(SETTING, SETTING)
    raters, run_models = data["raters"], data["run_models"]
    shared, every = predictions.shared_groups(data)
    outline_groups = {**shared, "two_architectures": every["two_architectures"]}
    weights = common.bootstrap_weights(len(data["native"]), run_models)

    # The scans in which the outlines of every two raters overlap.
    together = (data["agreement"][:, 0] > 0).all(axis=1)
    in_one_place = {name: x[together] if isinstance(x, np.ndarray) and len(x) == len(together) else x for name, x in data.items()}
    outlines, some = summarize_outlines(data, outline_groups), summarize_outlines(in_one_place, shared)
    for report, scans in ((outlines, data), (some, in_one_place)):
        # All groups draw from one stream of random numbers.
        report["shuffled_names"] = {group: x for group, x in shuffled_names(scans, every).items() if group in report["gaps"]}

    found = one_factor.one_factor(data)
    changed = predictions.changed_predictions(data, shared, weights, VERSIONS)
    resized = few_images.resized_for_a_rater(data, shared, weights, reported=GAINS)[0]["groups"]
    # The typical ratio, so that the largest tumors do not decide.
    law_of_gaps = one_factor.gap_law({**found, "ratio": found["median_ratio"]}, shared)
    opposite = law_checks.opposite_mismatch(data["prediction_areas"], data["reference_areas"], run_models, data["resized"])
    scores = changed["all"]["as_drawn"]["scores_pct"]
    circles = beside_the_circle(data["agreement"][:, 1], data["balls"])
    return {"tumor_change": {
        "runs": len(run_models), "models": data["names"].tolist(), "raters": raters.tolist(), "outlines": summarize_cases(),
        "empty_predictions": (data["prediction_areas"] == 0).sum(),
        "rater_agreement": {"original": 100 * data["agreement"][:, 0].mean(dtype=np.float64)},
        "far_from_the_usual_ratio": {"median_pct": law_checks.far_from_the_usual_ratio(data["prediction_areas"], data["reference_areas"])},
        "opposite_mismatch": pick(opposite, "opposite_pct", "gain_opposite_pp", "gain_others_pp"),
        **outlines, "drawn_in_one_place": some, "random_draws": random_draws(data, shared),
        "balls": dict(zip(raters.tolist(), 100 * data["balls"].mean(axis=0, dtype=np.float64))), "beside_the_ball": circles,
        "changed_predictions": changed, "size_mismatch": pick(one_factor.size_mismatch(found, data, shared, every), "rows"),
        "gap_law": {"by_median_volume": {group: {"expected": {"size": pick(x["expected"]["size"], "correlation")}}
                                         for group, x in law_of_gaps.items()}},
        "resized_for_a_rater": {"groups": {group: pick(x, "keep_pct", "gain") for group, x in resized.items()}},
        "law": {group: {kind: one_factor.below_the_limit(one_factor.members(found, some), kind) for kind in ("size", "size_by_median")}
                for group, some in shared.items()},
        "switching": {group: pick(taught.switching(scores, resized[group]["raters"]), "models_of_other_raters_pp") for group in ("all", "core")},
        "correlation_of_model_and_teacher_sizes": taught.size_correlation(outlines["spread"]["all"])}}
