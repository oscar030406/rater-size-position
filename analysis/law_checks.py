"""How far the law holds, and whether the gaps between models go the way that the sizes of models and raters name.

This uses the scores of the changed predictions, and those of the tumors in the same layout.
"""
import numpy as np
from scipy.special import erf

from analysis import common, one_factor, predictions
from redraw import law

TUMOR = ("tumor", "tumor")
SIZE_BANDS = (0, 5, 10, 20, np.inf)     # by how many percent the larger of two models exceeds the smaller


def with_peak_score(rows):
    """The gain that the law expects, with the peak score of the model instead of its mean Dice.

    The derivation asks for the peak score, which is not known before a model is resized.
    """
    return rows["expected_by_median"] * (100 - rows["mean_dice_pct"]) / (100 - rows["peak_pct"])


def peak_score(rows):
    """Expected and actual gains below the limit of the law, with either score."""
    near = one_factor.near_the_law(rows, "size_by_median")
    compared = {name: one_factor.agreement(expected, near["gain_by_median"])
                for name, expected in (("mean_dice", near["expected_by_median"]), ("peak", with_peak_score(near)))}
    return {name: {key: report[key] for key in ("correlation", "rms_error_pp")} for name, report in compared.items()}


def spread_of_errors(dice_pct):
    """Standard deviation of the log errors along an outline that a given Dice implies if they are normal around zero."""
    return np.sqrt(2 * np.pi) * (1 - dice_pct / 100)


def overstated_by(mismatch):
    """By what share the square exceeds the whole loss, for a mismatch in units of the spread of the errors.

    The square is the first term of an expansion of this loss.
    """
    whole = np.expm1(-mismatch**2 / 2) + mismatch * np.sqrt(np.pi / 2) * erf(mismatch / np.sqrt(2))
    return mismatch**2 / 2 / whole - 1


def within_the_spread(rows):
    """Expected and actual gains where the mismatch is smaller than the errors along the outline that the peak score implies.

    Also counts how many combinations below the fixed limit on the ratio lie there, by the peak score and by the mean Dice,
    and gives the largest mismatch among them in units of the spread.
    """
    mismatch = np.abs(np.log(rows["median_ratio"]))
    relative, by_mean = (mismatch / spread_of_errors(rows[score]) for score in ("peak_pct", "mean_dice_pct"))
    inside, near = relative < 1, mismatch < np.log(one_factor.SMALL_RATIO)
    report = one_factor.agreement(rows["expected_by_median"][inside], rows["gain_by_median"][inside])
    return {"rows": len(mismatch), "within": {name: report[name] for name in ("rows", "correlation", "rms_error_pp")},
            "below_the_limit": {"rows": near.sum(), "within": (near & inside).sum(), "within_by_mean_dice": (near & (by_mean < 1)).sum(),
                                "largest_in_spreads": relative[near].max()}}


def far_from_the_usual_ratio(outputs, references):
    """Percent of the images in which one size factor per model and rater still leaves the areas further apart than the law allows.

    The factor is the median over the images of the ratio of the areas. Images without an outline of either do not count.
    The areas are (image, run) and (image, rater), and the result is the median over all runs and raters.
    """
    ratio = law.log_ratios(references, outputs)
    far = np.abs(ratio - law.median_without_gaps(ratio)) > np.log(one_factor.SMALL_RATIO)
    return np.median(100 * far.sum(axis=0) / np.isfinite(ratio).sum(axis=0))


def opposite_mismatch(outputs, references, run_models, resized=None):
    """In how many images a model that usually draws much larger or smaller than a rater does the opposite, and what one factor does to these.

    Combinations of a model and a rater count if their usual ratio, the median over the images, lies beyond the limit of the
    law on average over the runs. Returns their number and the percent of the images with both outlines, averaged over runs
    and combinations. With ``resized``, the (image, rater, run, size of GRID) Dice, the gains are those from resizing all
    outputs of a run by its usual ratio, in points.
    """
    ratio = law.log_ratios(references, outputs)                                     # image, rater, run
    usual = law.median_without_gaps(ratio)
    beyond = np.stack([np.abs(usual[:, run_models == m].mean(axis=1)) for m in np.unique(run_models)], axis=1) > np.log(one_factor.SMALL_RATIO)
    if not beyond.any():
        return {"combinations": 0}
    far = beyond[:, run_models]                                                     # rater, run
    opposite, seen = ratio * np.sign(usual) < 0, np.isfinite(ratio)
    found = {"combinations": beyond.sum(), "opposite_pct": 100 * (opposite.sum(axis=0) / seen.sum(axis=0))[far].mean()}
    if resized is not None:
        curves = resized.reshape(-1, resized.shape[-1]).astype(np.float64)
        after = law.read_curves(curves, np.broadcast_to(usual, ratio.shape).ravel()).reshape(ratio.shape)
        gain = 100 * (after - resized[..., law.AS_DRAWN])
        found.update(gain_opposite_pp=gain[opposite & far].mean(), gain_others_pp=gain[seen & ~opposite & far].mean())
    return found


def log_sizes(areas, common_areas):
    """Log size of every column of (image, column) areas relative to a common reference: by the total area, and as the median over the images."""
    ratio = law.log_ratios(areas, common_areas[:, None])[..., 0]
    return {"total_area": np.log(np.maximum(areas.sum(axis=0), 1) / common_areas.sum()), "median_ratio": law.median_without_gaps(ratio)}


def moves(scores, of_models, of_raters):
    """For all pairs of models and of raters: the change of the gap in points, whether it goes toward the model that the
    log sizes name, and by how many percent the larger model exceeds the smaller."""
    (i, j), (a, b) = (np.triu_indices(len(x), 1) for x in (of_models, of_raters))
    gaps = scores[i] - scores[j]
    change = gaps[:, b] - gaps[:, a]
    apart = (of_models[i] - of_models[j])[:, None]
    right = apart * (of_raters[b] - of_raters[a]) * change > 0
    return change.ravel(), right.ravel(), np.broadcast_to(100 * np.expm1(np.abs(apart)), change.shape).ravel()


def counted(change, right):
    """The changes of at least 1 point, and how many of them go the way that the sizes name."""
    large = np.abs(change) >= one_factor.WORTH
    return {"changes_of_at_least_1pp": large.sum(), "of_these": (large & right).sum()}


def summarize():
    rows, change, far, opposite = {}, {}, {}, {}
    for setting, structure in [(s, t) for s, structures in predictions.SETTINGS.items() for t in structures] + [TUMOR]:
        data = predictions.load(setting, structure)
        groups, _ = predictions.shared_groups(data)
        found, taught = one_factor.one_factor(data), setting in common.TAUGHT_BY_ONE
        target = "taught_" + structure if taught and setting != "tumor" else structure
        rows.setdefault(target, []).append({group: one_factor.members(found, groups[group]) for group in ("all", "no_failed")})
        if setting == "tumor":
            continue
        outputs, references, common_areas = (data[name].astype(np.float64) for name in ("prediction_areas", "reference_areas", "common_areas"))
        far[f"{setting}/{structure}"] = {"median_pct": far_from_the_usual_ratio(outputs, references)}
        if taught:
            continue
        opposite.setdefault(structure, []).append(opposite_mismatch(outputs, references, data["run_models"]))
        of_runs, of_raters = log_sizes(outputs, common_areas), log_sizes(references, common_areas)
        for group in ("all", "no_failed"):
            m, r = groups[group]
            for measure in of_runs:
                size = np.array([np.nanmean(of_runs[measure][data["run_models"] == i]) for i in range(len(m))])
                pool = change.setdefault(group, {}).setdefault("skin" if structure == "lesion" else "eye", {}).setdefault(measure, [])
                pool.append(moves(found["dice_pct"][m][:, r], size[m], of_raters[measure][r]))

    direction = {}
    for group, pools in change.items():
        for pool, measures in pools.items():
            for measure, parts in measures.items():
                moved, right, apart = (np.concatenate(x) for x in zip(*parts))
                report = counted(moved, right)
                if pool == "eye" and measure == "total_area":
                    bands = [(apart >= low) & (apart < high) for low, high in zip(SIZE_BANDS, SIZE_BANDS[1:])]
                    report["by_size_difference"] = [counted(moved[band], right[band]) for band in bands]
                direction.setdefault(group, {}).setdefault(pool, {})[measure] = report

    rows = {target: {group: one_factor.pool([part[group] for part in parts]) for group in parts[0]} for target, parts in rows.items()}
    combined = {}
    for target, parts in opposite.items():
        weights = [part["combinations"] for part in parts]
        combined[target] = {"opposite_pct": np.average([part.get("opposite_pct", 0) for part in parts], weights=weights)} if any(weights) else {}
    return {"law_checks": {
        "spread_of_errors": {"square_exceeds_the_whole_loss_by_pct": {str(x): 100 * overstated_by(x) for x in (1, 2)},
                             "targets": {target: within_the_spread(some["all"]) for target, some in rows.items()}},
        "peak_score": {target: {group: peak_score(x) for group, x in rows[target].items()} for target in opposite},
        "direction": direction, "far_from_the_usual_ratio": far, "opposite_mismatch": combined}}
