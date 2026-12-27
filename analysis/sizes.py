"""Which model comes first as the reference grows, which pixels a change of rater contests between models, and how large a change
of the gaps the law expects."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import spearmanr

from analysis import common, references
from redraw import levels, planar

SETTINGS = tuple(common.EYES)
MAJORITY = "consensus"
WITHOUT_SINGLE_RATER_MODELS = [(s, t) for s in (*common.EYES, *common.SKIN) if s not in common.TAUGHT_BY_ONE for t in common.structures(s)]
# The two models and the two raters, the old and the new one, that serve as an example.
EXAMPLE = {"setting": "refuge", "structure": "cup", "models": ("segformer_b0", "fpn_convnext"), "raters": ("R7", "R1")}


def by_model(values, run_models):
    """Mean over images and training runs, as (model, ...), from (image, run, ...) values."""
    return np.stack([values[:, run_models == i].mean(axis=(0, 1), dtype=np.float64) for i in range(run_models.max() + 1)])


def size_products(native, prediction_areas, reference_areas, run_models, groups):
    """Expected and actual typical change of the gaps between models in every group, see levels.size_product.

    ``native`` is the Dice between 0 and 1 as (image, run, rater). The areas or volumes are (image, run) and (image, rater).
    """
    table, model_sizes, rater_sizes = by_model(native, run_models), by_model(prediction_areas, run_models), reference_areas.mean(axis=0)
    return {group: levels.size_product(table[m][:, r], model_sizes[m], rater_sizes[r]) for group, (m, r) in groups.items()}


def score_path(setting, structure):
    return common.SCORES / "sizes" / f"{setting}__{structure}.npz"


def log_sizes(reference_areas):
    """Mean log size of every reference relative to the raters. The last reference is the majority vote."""
    logs = levels.log_area(reference_areas)
    return (logs - logs[:, :-1].mean(axis=1, keepdims=True)).mean(axis=0)


def runs_by_seed(models, seeds):
    """The position of every training run as (seed, model). All models need the same seeds."""
    at = {run: i for i, run in enumerate(zip(models, seeds))}
    return np.array([[at[model, seed] for model in np.unique(models)] for seed in np.unique(seeds)])


def score(setting):
    """Dice with every rater and the majority vote at many sizes, and the pixels that every change of rater contests, image by image."""
    raters, masks, runs, images = common.load_setting(setting)
    predictions = common.load_predictions(runs, images)
    pairs = planar.ordered_pairs(len(raters))
    models, seeds = ([run[k] for run in runs] for k in (0, 1))
    order = runs_by_seed(models, seeds)
    for j, structure in enumerate(common.STRUCTURES):
        def outlines(i):
            drawn = common.unpack(masks[i, :, j])
            return np.concatenate((drawn, common.majority(drawn)[None]))

        reference_areas = np.stack([outlines(i).sum(axis=(1, 2)) for i in range(len(masks))])
        # One factor per reference puts all of them at the same mean log size. The first level is the reference as drawn.
        factors = np.exp(np.pad(levels.GRID - log_sizes(reference_areas)[:, None], ((0, 0), (1, 0))))

        def one(i):
            predicted, drawn = common.unpack(predictions[i, :, j]), outlines(i)
            return (*levels.score_levels(predicted, drawn, factors), predicted.sum(axis=(1, 2), dtype=np.int32),
                    *levels.contested_pixels(predicted[order], drawn[:-1], pairs))

        with ThreadPoolExecutor(common.WORKERS) as pool:
            dice, level_areas, prediction_areas, net, gross = map(np.stack, zip(*pool.map(one, range(len(images)))))
        common.save_npz(score_path(setting, structure), raters=raters, models=models, seeds=seeds, pairs=pairs, dice=dice, level_areas=level_areas,
                        prediction_areas=prediction_areas, reference_areas=reference_areas, net_pixels=net, gross_pixels=gross)


def load(setting, structure):
    with np.load(score_path(setting, structure)) as z:
        return {name: z[name] for name in z.files}


def passing_on(table, x, total, models):
    """The models that lead as one reference grows, from a (model, level) table, and whether every new leader draws larger."""
    winner, last, crossings = levels.first_places(table, x)
    starts, ends = np.r_[0, last + 1], np.r_[last, len(x) - 1]
    return {"segments": [{"model": str(models[winner[a]]), "from_level": int(a), "to_level": int(b)} for a, b in zip(starts, ends)],
            "changes": [{"x": float(at), "new_winner_larger": {"total_area": bool(total[winner[i + 1]] > total[winner[i]])}}
                        for at, i in zip(crossings, last)]}


def winners(data, models, run_models, groups):
    """First place against the size of the reference. x is the log size relative to the mean of the raters on the same image."""
    names, positions = [*data["raters"].tolist(), MAJORITY], log_sizes(data["reference_areas"])
    table = 100 * by_model(data["dice"], run_models).swapaxes(0, 1)                        # reference, model, level
    native, table = table[..., 0], table[..., 1:]
    logs, total = (by_model(areas, run_models) for areas in (levels.log_area(data["prediction_areas"]), data["prediction_areas"]))
    zero = levels.log_area(data["reference_areas"][:, :-1]).mean(axis=1)
    # Whole pixels keep the sizes reached a little off the grid.
    level_x = (levels.log_area(data["level_areas"][..., 1:]) - zero[:, None, None]).mean(axis=0)
    of_models = lambda values: dict(zip(models.tolist(), values.tolist()))
    result = {}
    for group, (m, r) in groups.items():
        first = models[m][native[:, m].argmax(axis=1)]
        ids = np.flatnonzero(r)
        result[group] = {
            "starts": {names[s]: {"x": positions[s], **passing_on(table[s][m], level_x[s], total[m], models[m])} for s in (*ids, len(r))},
            "called_winner": {"rows": [{"a": names[a], "b": names[b], "winner_a": str(first[a]), "winner_b": str(first[b])}
                                       for a, b in ids[planar.ordered_pairs(len(ids))]]}}
    return {
        "curves": {name: of_models(curves.round(2)) for name, curves in zip(names, table)}, "level_x": dict(zip(names, level_x.tolist())),
        "x_of_models": of_models(logs - zero.mean()), "x_of_raters": dict(zip(names, positions.tolist())),
        "first_place": dict(zip(names, models[native.argmax(axis=1)].tolist())), "model_sizes": {"total_area": of_models(total)}, "groups": result}


def reference_sizes(results, setting, structure):
    """Log total area of every reference as drawn, relative to the majority vote, from the summaries."""
    raters = results["reference_change"]["settings"][setting][structure]["spread"]["all"]["rater_sizes"]
    return {MAJORITY: 0.0, **{name: float(np.log(size)) for name, size in raters.items()}}


def changes_in_range(results, setting, structure, group):
    """Whether each new leader draws larger, for all changes of first place while the outlines of the vote or of one rater grow from the size
    of the smallest rater to that of the largest."""
    starts = results["winner_by_size"]["settings"][setting][structure]["groups"][group]["starts"]
    size = reference_sizes(results, setting, structure)
    own = [size[name] for name in starts if name != MAJORITY]
    return [x["new_winner_larger"] for name, q in starts.items() for x in q["changes"] if min(own) <= size[name] + x["x"] - q["x"] <= max(own)]


def foreground(data):
    """The mean area of the predictions and the raters' outlines in every image, the unit of contested areas."""
    return (data["prediction_areas"].mean(axis=1) + data["reference_areas"][:, :-1].mean(axis=1)) / 2


def contested(data, groups):
    """How much area every step contests in percent of the foreground, how much of it is left once pixels in favor of either model
    cancel, and how closely the net area follows the actual change of the gap in Dice."""
    scale = (100 / foreground(data))[:, None, None, None, None]
    # Both by model pair, step and rater pair.
    net, gross = (np.mean(data[f"{kind}_pixels"] * scale, axis=(0, 1), dtype=np.float64) for kind in ("net", "gross"))
    models, run_models = common.model_index(data["models"])
    table = 100 * by_model(data["dice"][:, :, :-1, 0], run_models)
    u, v = np.triu_indices(len(models), k=1)
    a, b = data["pairs"].T
    gaps = table[u] - table[v]
    change = gaps[:, b] - gaps[:, a]
    result = {}
    for group, (m, r) in groups.items():
        members = np.ix_(m[u] & m[v], r[a] & r[b])
        steps = {}
        for k, step in enumerate(levels.STEPS):
            whole, left = gross[:, k][members].mean(), np.abs(net[:, k][members]).mean()
            steps[step] = {"gross_pct": {"value": whole}, "remaining_pct": {"value": 100 * left / whole}}
        # Every pair of raters appears in both orders, so both variables have mean zero.
        x, y = net.sum(axis=1)[members], change[members]
        # With the areas by which Dice divides held at their mean, the net area is the change of the gap. The rest comes from these areas.
        result[group] = {"steps": steps, "actual_gap_change_on_whole_net": {
            "correlation": {"value": (x * y).sum() / np.sqrt((x**2).sum() * (y**2).sum())},
            "net_over_actual_pct": {"value": 100 * planar.rms(x) / planar.rms(y)},
            "rest_over_actual_pct": {"value": 100 * planar.rms(y - x) / planar.rms(y)}}}
    return result


def contested_in_example(data, seeds=slice(None)):
    """The net area in favor of the first model of the example and the whole contested area, averaged over training runs,
    in percent of the foreground, both as (image, step)."""
    names = np.unique(data["models"]).tolist()
    first, second = (names.index(model) for model in EXAMPLE["models"])
    u, v = np.triu_indices(len(names), k=1)
    models = np.flatnonzero((u == min(first, second)) & (v == max(first, second)))[0]
    raters = np.flatnonzero((data["raters"][data["pairs"]] == EXAMPLE["raters"]).all(axis=1))[0]
    # Pixels are averaged before they are scaled, so that runs that cancel leave exactly zero.
    net, gross = (data[f"{kind}_pixels"][:, seeds, models, :, raters].astype(np.float64).mean(axis=1) * (100 / foreground(data))[:, None]
                  for kind in ("net", "gross"))
    return net if first < second else -net, gross


def typical_image(data):
    """The image in which the first training runs of the example contest most nearly the average areas."""
    net, _ = contested_in_example(data)
    first_net, first_gross = contested_in_example(data, slice(1))
    whole = (np.log(first_gross + .1) - np.log(first_gross.mean(axis=0) + .1))**2
    favor = (first_net - net.mean(axis=0))**2 / net.var(axis=0)
    return int((whole + favor).sum(axis=1).argmin())


def example():
    net, _ = contested_in_example(load(EXAMPLE["setting"], EXAMPLE["structure"]))
    return {"steps": {step: {"images_favoring_the_first_pct": 100 * (x > 0).mean(), "images_favoring_the_second_pct": 100 * (x < 0).mean()}
                      for step, x in zip(levels.STEPS, net.T)}}


def expected_changes(setting, structure):
    """What the law expects of the gaps, from the scores against the outlines as drawn. Skin models are those trained with cross-entropy."""
    data = references.load(setting, structure)
    runs = np.char.startswith(data["models"], "bce/") if setting in common.SKIN else np.ones(len(data["models"]), dtype=bool)
    models, run_models = common.model_index(data["models"][runs])
    groups = common.member_groups(setting, models, data["raters"])
    return {"groups": size_products(data["native"][:, runs], data["prediction_areas"][:, runs], data["reference_areas"], run_models,
                                    {g: groups[g] for g in (*common.SHARED_GROUPS, "taught_architectures") if g in groups})}


def rank_correlations(rows):
    """How well the law, each spread alone and their product rank the actual changes over many settings, and how far off they are.

    The product has no scale of its own and takes one coefficient that is fitted to the actual changes.
    """
    by = {name: np.array([row[name] for row in rows]) for name in ("expected_rms_pp", "model_spread", "rater_spread", "actual_rms_pp")}
    by["product_of_spreads"], actual = by["model_spread"] * by["rater_spread"], by.pop("actual_rms_pp")
    off = {name: np.log(actual / by[name]) for name in ("expected_rms_pp", "product_of_spreads")}
    typical = lambda logs: np.exp(np.sqrt(np.mean(logs**2)))
    return {"rows": len(rows), "rank_correlation_with_actual": {name: float(spearmanr(x, actual)[0]) for name, x in by.items()},
            "typical_factor_between_actual_and_expected": {
                "law": typical(off["expected_rms_pp"]),
                "product_of_spreads_with_one_fitted_coefficient": typical(off["product_of_spreads"] - off["product_of_spreads"].mean())}}


def summarize():
    first, area = {}, {}
    for setting in common.EYES:
        for structure in common.STRUCTURES:
            data = load(setting, structure)
            models, run_models = common.model_index(data["models"])
            groups = common.member_groups(setting, models, data["raters"])
            groups = {g: groups[g] for g in common.SHARED_GROUPS if g in groups}
            first.setdefault(setting, {})[structure] = winners(data, models, run_models, groups)
            area.setdefault(setting, {})[structure] = {"groups": contested(data, groups)}
    law = {s: {t: expected_changes(s, t) for t in common.structures(s)} for s in (*common.EYES, *common.SKIN)}
    agreement = {group: {"eye_and_skin": rank_correlations([law[s][t]["groups"][group] for s, t in WITHOUT_SINGLE_RATER_MODELS])}
                 for group in ("all", "no_failed")}
    return {"winner_by_size": {"settings": first}, "disputed_area": {"settings": area, "example": example()},
            "coefficient": {"settings": law, "product_agreement": agreement}}
