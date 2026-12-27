"""Look into the first step from one rater to another, the change of size and position.

How much of it is one habit that all images share, whether it matters how an outline is resized, how many reversals of
two models have happened after it, and how far a random control varies from draw to draw.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from analysis import common, references
from redraw import planar

DRAWS = 20                                      # of the random control
CLEAR = 1.0                                     # points by which each of two models leads under one of two raters
REVERSALS = ("order_reversed", "clearly_reversed", "first_place_changed")


def score_path(setting, structure):
    return common.SCORES / "steps" / f"{setting}__{structure}.npz"


def average_change(outlines, pairs):
    """The area factor and the shift in whole pixels that turn one rater into another on average, for every ordered pair.

    The factor is the ratio of the total areas. The shift is the mean offset between the centers over the images in
    which both raters drew something. ``outlines`` is (image, rater, height, width).
    """
    height, width = outlines.shape[2:]
    areas = outlines.sum(axis=(2, 3), dtype=np.int64)
    moments = np.stack((outlines.sum(axis=3) @ np.arange(height), outlines.sum(axis=2) @ np.arange(width)), axis=-1)
    centers = moments / np.where(areas, areas, np.nan)[..., None]
    a, b = pairs.T
    return areas[:, b].sum(axis=0) / areas[:, a].sum(axis=0), np.rint(np.nanmean(centers[:, b] - centers[:, a], axis=0)).astype(int)


def score(setting):
    """Dice with the first rater of every pair after three other versions of the first step. Needs the scores of references.py.

    average gives all images the same factor and shift. scaled gives every image the area and center of the second rater, but
    keeps the proportions of the outline. draws switches single random picks of as many disputed pixels as the first step
    settles, and is averaged over the images.
    """
    raters, masks, runs, images = common.load_setting(setting)
    runs = [run for run, keep in zip(runs, common.main_runs([run[0] for run in runs])) if keep]
    predictions = common.load_predictions(runs, images)
    pairs = planar.ordered_pairs(len(raters))
    for j, structure in enumerate(common.structures(setting)):
        outlines = common.unpack(masks[:, :, j])
        factors, shifts = average_change(outlines, pairs)
        counts = references.disputed(references.load(setting, structure))
        switched = np.maximum(counts[:, 0] - counts[:, 1 + planar.METHODS.index("size_position")], 0).astype(int)

        def one(i):
            predicted, drawn, rng = common.unpack(predictions[i, :, j]), outlines[i], np.random.default_rng([common.BOOT_SEED, i])
            average = [planar.move_and_resize(drawn[a], shift, factor) for (a, _), shift, factor in zip(pairs, shifts, factors)]
            scaled = [planar.rescale(drawn[a], drawn[b]) for a, b in pairs]
            draws = [planar.random_draws(predicted, drawn[a], drawn[b], count, DRAWS, rng) for (a, b), count in zip(pairs, switched[i])]
            return planar.dice_table(predicted, average), planar.dice_table(predicted, scaled), np.stack(draws, axis=2)

        with ThreadPoolExecutor(common.WORKERS) as pool:
            average, scaled, draws = map(np.stack, zip(*pool.map(one, range(len(images)))))
        common.save_npz(score_path(setting, structure), average=average, scaled=scaled, draws=draws.mean(axis=0, dtype=np.float64))


def average_part_pct(whole, average):
    """Least-squares part of the whole change of the gaps that the average step accounts for. Both are (..., pair, model)."""
    # A shift of all models leaves the gaps between them alone.
    whole, average = (x - x.mean(axis=-1, keepdims=True) for x in (whole, average))
    return 100 * (average * whole).sum(axis=(-2, -1)) / np.square(whole).sum(axis=(-2, -1))


def count_reversals(native, midway, pairs, models, raters):
    """Count the orders of two models that reverse from one rater to another, and the changes of first place.

    ``native`` is (model, rater) in points, and ``midway`` holds named (model, pair) tables of the scores against the
    first rater of every ordered pair after some step. For every such table the reversals that have already happened there
    are counted, and the orders that are reversed there but not in the end.
    """
    keep = raters[pairs].all(axis=1)
    a, b = pairs[keep].T
    u, v = np.triu_indices(models.sum(), k=1)
    gaps, first = native[models][u] - native[models][v], native[models].argmax(axis=0)
    before, after = gaps[:, a], gaps[:, b]
    turned = before * after < 0
    clear = turned & (np.minimum(abs(before), abs(after)) >= CLEAR)
    moved = first[a] != first[b]
    count = lambda *found: dict(zip(REVERSALS, (int(x.sum()) for x in found)))
    report = {"order_kept": int((before * after > 0).sum()), **count(turned, clear, moved)}
    for name, table in midway.items():
        table = table[models][:, keep]
        here = table[u] - table[v]
        arrived = here * after > 0
        report[name] = {**count(turned & arrived, clear & arrived, moved & (table.argmax(axis=0) == first[b])),
                        "order_reversed_only_midway": int(((before * after > 0) & (here * after < 0)).sum())}
    return report


def add_counts(some):
    """Add the results of count_reversals over several settings."""
    return {name: add_counts([x[name] for x in some]) if isinstance(value, dict) else sum(x[name] for x in some) for name, value in some[0].items()}


def labeled(counts):
    return {name: labeled(value) if isinstance(value, dict) else {"count": value} for name, value in counts.items()}


def step_report(native, average, matched, at_random, run_models, pairs, groups):
    """The part of the average step in the changes of the gaps, the largest moves of a single gap, and the reversals, by group.

    The scores are (image, run, reference): of the raters, then of the first rater of every ordered pair after the average
    step, with the size and position of the second, and after pixels are switched at random.
    """
    n, k = native.shape[2], len(pairs)
    split = lambda table: (table[..., :n], table[..., n:].reshape(*table.shape[:-1], -1, k))
    scores = np.concatenate((native, average, matched), axis=2).astype(np.float64)
    point = split(common.mean_table(scores, run_models))
    resampled = split(planar.weighted_tables(scores, run_models, *common.bootstrap_weights(len(scores), run_models)) * 100)
    midway = {"size_and_position": point[1][:, 1], "random_pixels": common.mean_table(at_random, run_models)}
    gaps, reversals = {}, {}
    for group, members in groups.items():
        whole, parts = references.gaps_of_pairs(*point, pairs, *members)
        samples, some = references.gaps_of_pairs(*resampled, pairs, *members)
        gaps[group] = {"average": {"part_pct": float(average_part_pct(whole, parts[0])),
                                   "part_ci95_pct": common.interval(average_part_pct(samples, some[:, 0]))},
                       "size_and_position": {"largest_move_of_a_gap_pp": float(np.ptp(parts[1], axis=1).max())},
                       "shape": {"largest_move_of_a_gap_pp": float(np.ptp(whole - parts[1], axis=1).max())}}
        reversals[group] = count_reversals(point[0], midway, pairs, *members)
    return gaps, reversals


def shares_both_ways(native, moved, pairs, models, raters):
    """Shares of the squared changes of the gaps that size and position reproduce, and that shape reproduces, in percent.

    ``native`` is (model, rater) and ``moved`` (model, pair), scored after the first rater of a pair took the size and position
    of the second. Read for the reversed pair, this is the second rater with the shape of the first.
    """
    order = pairs.tolist()
    reverse = [order.index([b, a]) for a, b in order]
    whole, parts = references.gaps_of_pairs(native, np.stack((moved, moved[:, reverse]), axis=1), pairs, models, raters)
    return dict(zip(("size_position", "shape"), references.shares(whole, parts).tolist()))


def compare_draws(native, control, draws, pairs, groups):
    """What the control leaves of the changes of the gaps, in percent, and the reversals it brings, first for the average over all draws.

    ``control`` is (model, pair) and ``draws`` (model, draw, pair).
    """
    tables = np.concatenate((control[:, None], draws), axis=1)
    result = {}
    for group, members in groups.items():
        moves = references.left_pct(references.shares(*references.gaps_of_pairs(native, tables, pairs, *members)))
        counts = count_reversals(native, dict(enumerate(tables.swapaxes(0, 1))), pairs, *members)
        result[group] = moves, np.array([counts[k]["order_reversed"] for k in range(tables.shape[1])])
    return result


def spread_of_draws(found):
    """The results of compare_draws as the average over all draws and the least and the most of single draws."""
    least_and_most = lambda values: {"average": values[0], "draws": [values[1:].min(), values[1:].max()]}
    return {group: {"moves_pct": least_and_most(moves), "order_reversed": least_and_most(counts)} for group, (moves, counts) in found.items()}


def shape_changes_more(before, after):
    """Percent of the images and pairs of raters in which the shape step changes more pixels than the raters disagree on.

    The control then switches all of these, which are fewer.
    """
    return {"pairs_pct": 100 * (after > before)[before > 0].mean()}


def summarize():
    average = {"settings": {}, "skin": {}, "reversals": {}}
    scaled = {"settings": {}, "skin": {}}
    draws = {"draws": DRAWS, "settings": {}, "skin": {}, "shape_changes_more": {}}
    pooled, drawn_reversals = {"eye": {}, "skin": {}}, {"eye": {}, "skin": {}}
    for setting, structure in ((s, t) for s in (*common.EYES, *common.SKIN) for t in common.structures(s)):
        data = references.load(setting, structure)
        runs, pairs = common.main_runs(data["models"]), data["pairs"]
        models, run_models = common.model_index(data["models"][runs])
        groups = common.shared_groups(setting, models, data["raters"])
        redrawn, native = references.with_random_control(data)[:, runs], data["native"][:, runs]
        matched, at_random = (redrawn[:, :, references.REPORTED.index(method)] for method in ("size_position", "random_pixels"))
        with np.load(score_path(setting, structure)) as z:
            steps = {name: z[name] for name in z.files}

        on_skin, taught = setting in common.SKIN, setting in common.TAUGHT_BY_ONE
        scope = "skin" if on_skin else "eye"
        place = ("skin", setting.removeprefix("skin_"), "bce") if on_skin else ("settings", setting, structure)
        put = lambda block, value: block[place[0]].setdefault(place[1], {}).update({place[2]: value})
        gaps, reversals = step_report(native, steps["average"], matched, at_random, run_models, pairs, groups)
        put(average, {"gaps": gaps, "reversals": {group: labeled(x) for group, x in reversals.items()}})
        by_model = common.mean_table(native, run_models)
        if not taught:
            for group, counts in reversals.items():
                pooled[scope].setdefault(group, []).append(counts)
            table = common.mean_table(steps["scaled"], run_models)
            put(scaled, {"gaps": {group: {step: {"left_pct": float(references.left_pct(share))} for step, share in
                                          shares_both_ways(by_model, table, pairs, *members).items()} for group, members in groups.items()}})
        single = np.stack([100 * steps["draws"][:, run_models == m].mean(axis=1) for m in range(len(models))])
        found = compare_draws(by_model, common.mean_table(at_random, run_models), single, pairs, groups)
        put(draws, spread_of_draws(found))
        counts = references.disputed(data)
        draws["shape_changes_more"][setting if on_skin else f"{setting}__{structure}"] = shape_changes_more(
            counts[:, 0], counts[:, 1 + planar.METHODS.index("size_position")])
        if not taught:
            for group, (_, counts) in found.items():
                drawn_reversals[scope][group] = drawn_reversals[scope].get(group, 0) + counts
    # The pooled counts leave out the models that learned from single raters.
    average["reversals"] = {scope: {group: labeled(add_counts(some)) for group, some in found.items()} for scope, found in pooled.items()}
    draws["reversals"] = {scope: {group: {"order_reversed": {"average": counts[0], "draws": [counts[1:].min(), counts[1:].max()]}}
                                  for group, counts in some.items()} for scope, some in drawn_reversals.items()}
    return {"average_step": average, "scaled_redraw": scaled, "random_draws": draws}
