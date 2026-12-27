"""One factor for all outputs of a model: what resizing to a rater gains, and how the gaps change, beside what the law expects."""
from itertools import pairwise

import numpy as np

from analysis import common
from redraw import law, planar
from redraw.levels import GRID

GROWN = law.AS_DRAWN + 4        # the size on the grid, 22% larger than the output, that shows which pixels are added first


def right_among_added(curves, references, outputs, canvas):
    """Percent of the pixels that join a growing output and lie in the outline of the rater, as (rater, run).

    An output stops growing when it fills the ``canvas``, given in the units of the areas.
    """
    areas = lambda size: np.minimum(outputs * np.exp(GRID[size]), canvas)
    shared = lambda size: (curves[..., size] * (areas(size)[:, None] + references[:, :, None]) / 2).sum(axis=0)
    return 100 * (shared(GROWN) - shared(law.AS_DRAWN)) / np.maximum(areas(GROWN) - areas(law.AS_DRAWN), 1e-9).sum(axis=0)


def one_factor(data, canvas=np.inf, by_probability=False):
    """What outputs gain when all of them are multiplied by the size ratio between a rater and a model, beside what the law expects.

    Returns {name: (model, rater) values}. The ratio of rater to model is that of the total areas (``ratio``) or the median
    over the images in which both have an area (``median_ratio``). Outputs grow or shrink by the distance to their outline, or
    ``by_probability`` in the order of the model's probabilities. The expectation needs the ratio and the mean Dice of the
    model over the raters, and nothing is fitted. ``shift`` is the mean distance of the centers in radii, ``best_gain`` the
    gain from the best of all factors, and ``peak_pct`` the best score that one factor and one shift reach.
    """
    references, outputs = data["reference_areas"].astype(np.float64), data["prediction_areas"].astype(np.float64)
    mix = law.model_mix(data["run_models"], np.ones((1, len(data["run_models"]))))[0]
    over_seeds = lambda table: np.einsum("mu,ru->mr", mix, table)
    read = lambda curves, x: law.read_curves(curves.reshape(-1, len(GRID)), x.ravel()).reshape(x.shape)
    mean = lambda name: data[name].mean(axis=0, dtype=np.float64)

    resized = mean("resized")                                                                   # rater, run, size
    native = resized[..., law.AS_DRAWN]
    # A run without any foreground has nothing to resize.
    ratio = np.log(references.sum(axis=0)[:, None] / np.maximum(outputs.sum(axis=0), 1))
    median = np.nan_to_num(law.median_without_gaps(law.log_ratios(references, outputs)))
    dice = over_seeds(native)
    mean_dice = np.broadcast_to(dice.mean(axis=1, keepdims=True), dice.shape)
    found = {
        "ratio": np.exp(over_seeds(ratio)), "median_ratio": np.exp(over_seeds(median)), "mean_dice_pct": 100 * mean_dice, "dice_pct": 100 * dice,
        "expected_by_total": law.expected_gain(mean_dice, over_seeds(ratio**2)), "gain_by_total": 100 * over_seeds(read(resized, ratio) - native),
        "expected_by_median": law.expected_gain(mean_dice, over_seeds(median**2)), "gain_by_median": 100 * over_seeds(read(resized, median) - native),
        "best_gain": 100 * over_seeds(resized.max(axis=-1) - native),
        "right_by_distance": over_seeds(right_among_added(data["resized"], references, outputs, canvas))}
    if "moved" in data:
        radius = law.squared_radius(references.mean(axis=0), data["shifts"].shape[-1])
        found["shift"] = np.sqrt(over_seeds((data["shifts"].astype(np.float64)**2).sum(axis=-1) / radius[:, None]))
        found["peak_pct"] = 100 * over_seeds(mean("moved").max(axis=-1))
    if by_probability:
        ranked = mean("ranked")
        found["gain_by_probability"] = 100 * over_seeds(read(ranked, median) - ranked[..., law.AS_DRAWN])
        found["right_by_probability"] = over_seeds(right_among_added(data["ranked"], references, outputs, canvas))
    return found


# The names in one_factor of the ratio, the expected and the actual gain.
KINDS = {"size": ("ratio", "expected_by_total", "gain_by_total"), "size_by_median": ("median_ratio", "expected_by_median", "gain_by_median"),
         "size_by_probability": ("median_ratio", "expected_by_median", "gain_by_probability")}
SMALL_RATIO = 1.5                               # the law holds for small mismatches, and is judged below this ratio
RATIO_BANDS = (1, 1.1, 1.2, SMALL_RATIO, np.inf)        # by how much the larger of two sizes exceeds the smaller
WORTH = 1.0                                     # points of Dice that count as a large gain or change


def members(found, group):
    """The combinations of a model and a rater in one group, as {name: (combination,) values}."""
    m, r = group
    return {name: table[m][:, r].ravel() for name, table in found.items()}


def pool(parts):
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def where(rows, keep):
    return {name: values[keep] for name, values in rows.items()}


def larger_over_smaller(ratio):
    return np.exp(np.abs(np.log(ratio)))


def agreement(expected, actual):
    """How the gains that are expected compare with the actual ones."""
    if len(actual) < 3:
        return {"rows": len(actual)}
    return {"rows": len(actual), "expected_gain_pp": expected.mean(), "gain_pp": actual.mean(),
            "correlation": np.corrcoef(expected, actual)[0, 1], "rms_error_pp": planar.rms(actual - expected)}


def within_a_factor_of_2(expected, actual, by_law=None):
    """Percent of the gains of at least 1 point, expected by the law or actual, for which the expectation is off by at most a factor of 2."""
    large = np.maximum(expected if by_law is None else by_law, actual) >= WORTH
    ratio = actual[large] / expected[large]
    return {"where_either_is_at_least_1pp": {"within_a_factor_of_2_pct": 100 * ((ratio >= .5) & (ratio <= 2)).mean()}} if large.any() else {}


def near_the_law(rows, kind):
    """The rows whose ratio is small enough for the law."""
    return where(rows, larger_over_smaller(rows[KINDS[kind][0]]) < SMALL_RATIO)


def below_the_limit(rows, kind):
    _, expected, gain = KINDS[kind]
    near = near_the_law(rows, kind)
    return {f"up_to_{SMALL_RATIO:g}": agreement(near[expected], near[gain])}


def by_ratio(rows, kind):
    """Expected and actual gains by the size of the mismatch."""
    ratio, expected, gain = (rows[name] for name in KINDS[kind])
    apart, bands = larger_over_smaller(ratio), []
    for low, high in pairwise(RATIO_BANDS):
        here = (apart >= low) & (apart < high)
        bands.append({"from_ratio": low, "to_ratio": high if np.isfinite(high) else None, "rows": here.sum(), **({} if not here.any() else {
            "expected_gain_pp": expected[here].mean(), "gain_pp": gain[here].mean(), "rms_error_pp": planar.rms((gain - expected)[here])})})
    return bands


def line_error(rows):
    """RMS error of a straight line in the log ratio, with one fitted factor, in place of the square that the law expects."""
    expected, gain = rows["expected_by_median"], rows["gain_by_median"]
    steepness = law.expected_gain(rows["mean_dice_pct"] / 100, 1)
    line = np.sqrt(expected * steepness)
    return planar.rms(line @ gain / (line @ line) * line - gain)


def right_where_needed(rows):
    """Mean share of right pixels among those that join a growing output, where the rater draws larger than the grown output.

    ``by_the_law`` is the share at which the output gains exactly what the law expects from this growth.
    """
    step = GRID[GROWN]
    larger = where(rows, rows["median_ratio"] >= np.exp(step))
    count = len(larger["dice_pct"])
    if not count:
        return {"rows": 0}
    ratio, dice = larger["median_ratio"], larger["dice_pct"]
    grown = dice + law.expected_gain(larger["mean_dice_pct"] / 100, np.log(ratio)**2 - (np.log(ratio) - step)**2)
    # Areas in units of the output as it is. The shared area is half of the Dice times the sum of both areas.
    needed = (grown * (np.exp(step) + ratio) - dice * (1 + ratio)) / 2 / np.expm1(step)
    measured = {name.removeprefix("right_"): x.mean() for name, x in larger.items() if name.startswith("right_")}
    return {"rows": count, **measured, "by_the_law": needed.mean()}


def size_alone(rows, cup):
    """The gain that grows with the squared log ratio alone, however accurate the model is, with one coefficient fitted to the cup."""
    near, seen = near_the_law(rows, "size_by_median"), near_the_law(cup, "size_by_median")
    square = lambda some: np.log(some["median_ratio"])**2
    if not len(near["ratio"]):
        return {}
    coefficient = square(seen) @ seen["gain_by_median"] / (square(seen) @ square(seen))
    return within_a_factor_of_2(coefficient * square(near), near["gain_by_median"], near["expected_by_median"])


def pooled_size_mismatch(found):
    """The comparison of expected and actual gains over all settings of a structure, with models taught by single raters apart.

    ``found`` holds (tables of one_factor, groups) of every (setting, structure).
    """
    pools = {}
    for (setting, structure), (tables, groups) in found.items():
        target = pools.setdefault("taught_" + structure if setting in common.TAUGHT_BY_ONE else structure, {g: [] for g in common.SHARED_GROUPS})
        for group in target:
            if group in groups:
                target[group].append(members(tables, groups[group]))
    empty = {name: np.empty(0) for name in tables}
    pools = {target: {group: pool(parts) if parts else empty for group, parts in some.items()} for target, some in pools.items()}
    report = {}
    for target, some in pools.items():
        for group, rows in some.items():
            block = {kind: below_the_limit(rows, kind) for kind in ("size", "size_by_median")}
            if not target.startswith("taught_"):
                near = near_the_law(rows, "size_by_median")
                for kind in block:
                    block[kind]["bands"] = by_ratio(rows, kind)
                if len(near["ratio"]):
                    block["size_by_median"]["up_to_1.5"].update(within_a_factor_of_2(near["expected_by_median"], near["gain_by_median"]))
                    block["size_by_median"].update(search_adds_pp={"mean": (rows["best_gain"] - rows["gain_by_median"]).mean()},
                                                   powers={"line_rms_error_pp": line_error(near)})
                block["right_among_added_pct"] = right_where_needed(rows)
                block["size_alone"] = {} if target == "cup" else {"fitted_on_cup": size_alone(rows, pools["cup"][group])}
            report.setdefault(target, {})[group] = block
    return report


def size_mismatch(found, data, groups, every_group):
    """The table for every model and rater, and its summary in every group."""
    names, raters = data["names"].tolist(), data["raters"].tolist()
    judged = lambda rows: {kind: agreement(rows[KINDS[kind][1]], rows[KINDS[kind][2]]) for kind in ("size", "size_by_median")}
    return {"groups": {group: judged(members(found, some)) for group, some in groups.items()}, "rows": [
        {"model": model, "rater": rater, "groups": [group for group, (m, r) in every_group.items() if m[i] and r[j]],
         "area_of_rater_over_model": found["ratio"][i, j], "median_area_ratio": found["median_ratio"][i, j],
         "mean_dice_pct": found["mean_dice_pct"][i, j],
         **{kind: {"expected_gain_pp": found[KINDS[kind][1]][i, j], "gain_pp": found[KINDS[kind][2]][i, j]} for kind in ("size", "size_by_median")}}
        for i, model in enumerate(names) for j, rater in enumerate(raters)]}


def gap_law(found, groups, dimensions=2):
    """The change of every gap between two models from one rater to another, beside the change that the law expects.

    Expected is what the squared mismatches of the four pairs of a model and a rater add up to, with one coefficient for
    all. ``same_direction`` counts the changes of at least 1 point and how many of them go the way expected. The correlation
    counts every pair in both orders, so that it does not depend on how the names are sorted.
    """
    size = np.log(found["ratio"])**2
    mismatch = {"size": size}
    if "shift" in found:
        position = dimensions * found["shift"]**2
        mismatch.update(position=position, size_and_position=size + position)
    report = {}
    for group, (m, r) in groups.items():
        (i, j), (a, b) = np.triu_indices(m.sum(), 1), np.triu_indices(r.sum(), 1)

        def changes(table):
            gaps = table[m][:, r][i] - table[m][:, r][j]
            return (gaps[:, b] - gaps[:, a]).ravel()

        actual = changes(found["dice_pct"])
        large = np.abs(actual) >= WORTH
        report[group] = {"expected": {}}
        for name, squares in mismatch.items():
            expected = -changes(law.expected_gain(found["dice_pct"][m][:, r].mean() / 100, squares))
            toward = (expected * actual > 0) & (np.abs(expected) > law.ROUNDING)
            # Around zero, because every pair counts in both orders.
            correlation = expected @ actual / np.sqrt((expected @ expected) * (actual @ actual)) if len(actual) > 2 else None
            report[group]["expected"][name] = {
                "rms_pp": planar.rms(expected), "correlation": correlation,
                "same_direction": {"changes_of_at_least_1pp": large.sum(), "of_these": (toward & large).sum()}}
    return report


def pooled_gap_law(settings):
    """The counts of same_direction over all settings of the eye whose models did not learn from one rater each."""
    counts = {}
    for setting in common.EYES:
        for block in settings[setting].values() if setting not in common.TAUGHT_BY_ONE else ():
            for group, report in block["gap_law"].items():
                for kind in ("size", "size_and_position"):
                    total = counts.setdefault(group, {}).setdefault(kind, {"changes_of_at_least_1pp": 0, "of_these": 0})
                    for name, count in report["expected"][kind]["same_direction"].items():
                        total[name] += count
    return {"same_direction": {"eye": counts}}
