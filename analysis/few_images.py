"""Keep one model and suit it to a new rater with a few outlined images."""
from itertools import pairwise

import numpy as np
from scipy.stats import rankdata

from analysis import common
from redraw import law, planar

DRAWS = 1000                                # choices of the images that a new rater outlines
SIZES = (1, 3, 5, 10, 20, 40)               # how many images the rater outlines
INTERVAL_SIZES = (3, 5, 10, 20)             # those for which there is an interval
# Resamples of how a new rater outlines a few images.
SUBSET_SEED = 20261223
SUBSET_BOOT_COUNT = 1000
SUBSETS_PER_REPLICATE = 50


def resampled_subsets(cases, size):
    """Images that a new rater outlines, drawn without replacement from every resampled data set, as (resample, subset, position).

    ``cases`` tells how often every resample holds each image, as (resample, image).
    """
    rng, images = np.random.default_rng([SUBSET_SEED, 1]), np.arange(cases.shape[1])
    return np.stack([np.stack([rng.choice(drawn, size, replace=False) for _ in range(SUBSETS_PER_REPLICATE)])
                     for drawn in (np.repeat(images, counts) for counts in cases)])


def without_own(scores, data):
    """(..., run, rater) scores in which no model that learned from a rater can be the best one for this rater."""
    if data["setting"] not in common.TAUGHT_BY_ONE:
        return scores
    teachers = np.array([name.split("/")[0] for name in data["models"].tolist()])
    return np.where(teachers[:, None] == data["raters"], -1, scores)


def available_references(data):
    """Scores as (image, run, reference) under what exists before a new rater draws, and (reference, new rater) pairs.

    This is the vote of all raters but the new one, or if there are no votes the outline of each other rater.
    """
    k = len(data["raters"])
    if "votes" in data:
        return without_own(data["votes"], data), np.repeat(np.arange(k)[:, None], 2, axis=1)
    return data["as_drawn"], planar.ordered_pairs(k)


def subset_order(n, size):
    """The images that a new rater outlines in every draw, as (draw, position)."""
    rng = np.random.default_rng(SUBSET_SEED)
    return np.stack([rng.permutation(n)[:size] for _ in range(DRAWS)])


def subset_sizes(n):
    """How many outlined images are tried with n images, and for which of these numbers there is an interval."""
    sizes = [size for size in SIZES if size <= n / 2]
    return sizes, [size for size in INTERVAL_SIZES if size in sizes]


def fit_for_raters(data, weights, order, sizes):
    """The tables of fitted_scores in percent for every way to adapt a model: a new size in the order of the distance to
    the outline, of the probability, or of the better of both, and a new threshold."""
    curves = {"resized": (data["resized"], law.AS_DRAWN)}
    if "ranked" in data:
        curves["resized_by_probability"] = data["ranked"], law.AS_DRAWN
        curves["resized_in_either_order"] = np.concatenate((data["resized"], data["ranked"]), axis=-1), law.AS_DRAWN
    if "cut_dice" in data:
        curves["threshold"] = data["cut_dice"], law.AT_HALF
    return {way: [100 * t for t in law.fitted_scores(table, start, data["run_models"], *weights, order, sizes)]
            for way, (table, start) in curves.items()}


def follow_kept(ways, leading, pairs, best_among=None):
    """Follow the model that leads under the available reference to the new rater.

    ``leading`` is (replicate, model, reference), and ``pairs`` lists (reference, new rater). Returns the kept model as
    (replicate, pair), its score as it is, its scores after few images as {way: (replicate, size, draw, pair)}, and the
    gains over the kept model as it is, averaged over raters and draws. Gains from few images are measured on the images
    that are not outlined, for the kept model too. ``best_among`` replaces the scores among which the best model is found.
    """
    a, b = pairs.T
    kept = leading[..., a].argmax(axis=1)

    def of_kept(table):
        at = kept.reshape(len(kept), *[1] * (table.ndim - 2), len(b))
        return np.take_along_axis(table[..., b], at, axis=-2)[..., 0, :]

    native, _, _, few_native = ways["resized"]
    keep, few_keep = of_kept(native), of_kept(few_native)
    few = {way: of_kept(tables[2]) for way, tables in ways.items()}
    gain = {way: {"all_images": (of_kept(tables[1]) - keep).mean(axis=-1), "few": (few[way] - few_keep).mean(axis=(2, 3))}
            for way, tables in ways.items()}
    if "threshold" in gain:
        gain["resized_minus_threshold"] = {"few": gain["resized"]["few"] - gain["threshold"]["few"]}
    best = (native if best_among is None else best_among)[..., b].max(axis=1)
    gain["best_model"] = {"all_images": (best - keep).mean(axis=-1)}
    if best_among is None:
        # The best model on the images that are not outlined, on which the resized one is scored too.
        gain["resized_minus_best_model"] = {"few": (few["resized"] - few_native[..., b].max(axis=-2)).mean(axis=(2, 3))}
    return kept, keep, few, gain


# What to report of every gain: the mean on all images, the mean on few images, and the interval of the latter.
REPORTED_GAINS = {"resized": ("all_images", "few", "ci95"), "resized_by_probability": ("few", "ci95"), "resized_in_either_order": ("few", "ci95"),
                  "threshold": ("few",), "resized_minus_threshold": ("ci95",), "best_model": ("all_images",), "resized_minus_best_model": ("ci95",)}
# The same for the model that led on the data it learned from.
REPORTED_AT_HOME = {"resized": ("all_images", "few", "ci95"), "threshold": ("few",), "best_model": ("all_images",)}


def gain_entries(point, samples, reported, sizes, tested):
    report = {}
    for name, wanted in reported.items():
        if name not in point:
            continue
        report[name] = {"all_images": {"mean_pp": point[name]["all_images"][0]}} if "all_images" in wanted else {}
        if "few" in wanted or "ci95" in wanted:
            entries = {str(size): {"mean_pp": point[name]["few"][0, i]} if "few" in wanted else {} for i, size in enumerate(sizes)}
            for i, size in enumerate(tested if "ci95" in wanted else ()):
                entries[str(size)]["ci95_pp"] = common.interval(np.concatenate([sample[name]["few"][:, i] for sample in samples]))
            report[name]["few"] = entries
    return report


GAIN_BANDS = (0, .5, 1, 2, 4, np.inf)       # expected gain in points


def outcomes(expected, gained, with_losses=True):
    """What the law expected of some trained copies and what they gained, in points, with the share that lost and their mean loss."""
    if not len(gained):
        return {"cases": 0}
    lost = gained[gained < -law.ROUNDING]
    report = {"cases": len(gained), "expected_pp": expected.mean(), "gain_pp": gained.mean(), "worse_pct": 100 * len(lost) / len(gained)}
    return {**report, "loss_of_worse_pp": -lost.mean() if len(lost) else 0.0} if with_losses else report


def by_expected_gain(expected, gained, with_losses=True):
    report = []
    for low, high in pairwise(GAIN_BANDS):
        here = (expected >= low) & (expected < high)
        report.append({"from_pp": low, "to_pp": high if np.isfinite(high) else None, **outcomes(expected[here], gained[here], with_losses)})
    return report


def chance_to_tell(score, worse):
    """The chance that of two cases the one that ended worse has the lower score, with ties as one half (area under the ROC curve)."""
    count, others = worse.sum(), (~worse).sum()
    return 1 - (rankdata(score)[worse].sum() - count * (count + 1) / 2) / (count * others) if count and others else None


def forecast(expected, gained, mismatch):
    """How far the expected gains lie from the actual ones, in points, and how well they tell which cases end worse, beside the mismatch alone."""
    worse = gained < -law.ROUNDING
    return {"rms_error_pp": np.sqrt(np.mean((expected - gained)**2)),
            "chance_to_tell_worse": {"law": chance_to_tell(expected, worse), "mismatch_alone": chance_to_tell(mismatch, worse)}}


def mismatch_from_few(data, order, sizes):
    """The median log ratio of the areas over the outlined images, as (size, draw, rater, run). An output without any ratio gets 0."""
    ratios = law.log_ratios(data["reference_areas"], data["prediction_areas"])
    return np.stack([np.nan_to_num(law.median_without_gaps(ratios[order[:, :size]], axis=1)) for size in sizes])


def expected_from_few(data, mismatch, order, sizes):
    """Points that the law lets one expect from one factor, judged from the outlined images, as (size, draw, rater, run)."""
    native = data["as_drawn"].swapaxes(1, 2).astype(np.float64)
    return np.stack([law.expected_gain(native[order[:, :size]].mean(axis=1), some**2) for size, some in zip(sizes, mismatch)])


def by_teacher(table, models, raters):
    """Turn the model axis of a (..., model, rater) table into a teacher and an architecture axis."""
    architectures = sorted({name.split("/")[1] for name in models})
    index = np.array([[models.tolist().index(f"{teacher}/{name}") for name in architectures] for teacher in raters])
    return table[..., index.ravel(), :].reshape(*table.shape[:-2], *index.shape, len(raters))


def own_and_others(table, data, group):
    m, r = group
    return law.own_and_others(by_teacher(table[..., m, :][..., r], data["names"][m], data["raters"][r]))


def from_other_teachers(tables, data, groups, sizes):
    """Share of the distance to the models taught by the new rater that resizing the models of the other teachers covers."""
    report = {}
    for group in ("all", "core"):
        (own, others), (_, others_all), (_, others_few), (few_own, few_others) = (
            [scores.mean(axis=-1)[0] for scores in own_and_others(table, data, groups[group])] for table in tables)
        few = [x.mean(axis=1) for x in (others_few, few_others, few_own)]
        report[group] = {"gap_pp": {"mean_pp": own - others}, "gap_closed": {
            "all_images": {"pct": 100 * (others_all - others) / (own - others)},
            "few": {str(size): {"pct": 100 * (after - before) / (reach - before)} for size, after, before, reach in zip(sizes, *few)}}}
    return report


def lead_of_own_teacher(data, groups):
    """How the lead of the models taught by the scoring rater over those taught by the others divides among the raters."""
    report, table = {}, common.mean_table(data["as_drawn"], data["run_models"])
    for group in ("all", "core"):
        own, others = own_and_others(table, data, groups[group])
        report[group] = {"share_of_raters_pct": dict(zip(data["raters"][groups[group][1]].tolist(), 100 * (own - others) / (own - others).sum()))}
    return report


def resized_for_a_rater(data, groups, weights, at_home=None, reported=REPORTED_GAINS):
    """What a new rater gains when one model is kept and adapted to a few outlined images, beside the best choice of another model.

    ``at_home`` holds the mean score of every model on the data that they learned from. With it, the gains are also counted
    for the model that led there. ``reported`` names the gains to report. Returns the report, and per group and number of
    images the expected gain, the actual gain and the size of the mismatch for every trained copy, rater and draw.
    """
    n, run_models, raters = len(data["resized"]), data["run_models"], data["raters"].tolist()
    sizes, tested = subset_sizes(n)
    first, pairs = available_references(data)
    order = subset_order(n, max(sizes))
    weights = [w[:SUBSET_BOOT_COUNT] for w in weights]
    subsets = resampled_subsets(weights[0], max(tested))
    # Pairs of the available reference and the new rater, numbered within every group.
    within = {g: np.searchsorted(np.flatnonzero(r), pairs[r[pairs].all(axis=1)]) for g, (_, r) in groups.items()}

    def follow(some, images, counts):
        ways = fit_for_raters(data, some, images, counts)
        leading = planar.weighted_tables(first.astype(np.float64), run_models, *some)
        inside = lambda m, r: {way: [t[..., m, :][..., r] for t in tables] for way, tables in ways.items()}
        found = {g: follow_kept(inside(m, r), leading[:, m][..., r], within[g]) for g, (m, r) in groups.items()}
        home = None
        if at_home is not None:
            everywhere = np.broadcast_to(at_home[:, None], leading.shape)
            home = {g: follow_kept(inside(m, r), everywhere[:, m][..., r], within[g]) for g, (m, r) in groups.items()}
        return ways, found, home

    ways, point, home = follow(common.equal_weights(data), order[None], sizes)
    samples = [follow(block[:2], block[2], tested)[1:] for block in common.blocks((*weights, subsets))]

    # The same with every trained copy as a model of its own.
    copies = np.arange(len(run_models))
    of_copies = [100 * t for t in law.fitted_scores(data["resized"], law.AS_DRAWN, copies, *common.equal_weights(data), order[None], sizes)]
    gained = np.swapaxes((of_copies[2] - of_copies[3])[0], -1, -2)                      # size, draw, rater, copy
    mismatch = mismatch_from_few(data, order, sizes)
    expected = expected_from_few(data, mismatch, order, sizes)
    report, single = {}, {}
    for g, (m, r) in groups.items():
        kept, keep, few, gain = point[g]
        names, new = data["names"][m], np.flatnonzero(r)[within[g][:, 1]]
        among = m[run_models]
        copy_gain = follow_kept({"resized": [t[..., among, :][..., r] for t in of_copies]},
                                first.mean(axis=0, dtype=np.float64)[None][:, among][..., r], within[g],
                                without_own(of_copies[0], data)[:, among][..., r])[-1]
        runs_of = [run_models == np.flatnonzero(m)[model] for model in kept[0]]
        single[g] = {str(size): [np.concatenate([table[i][:, b][:, runs].ravel() for b, runs in zip(new, runs_of)])
                                 for table in (expected, gained, abs(mismatch))] for i, size in enumerate(sizes)}
        report[g] = {
            "keep_pct": keep.mean(), "gain": gain_entries(gain, [sample[0][g][-1] for sample in samples], reported, sizes, tested),
            "single_networks": {"best_network": {"all_images": copy_gain["best_model"]["all_images"][0]},
                                "resized": {"few": dict(zip(map(str, sizes), copy_gain["resized"]["few"][0]))}},
            "by_expected_gain": {size: by_expected_gain(*cases[:2], with_losses=False) for size, cases in single[g].items()}, "raters": {}}
        for q, b in enumerate(new):
            report[g]["raters"].setdefault(raters[b], []).append({
                "kept_model": str(names[kept[0, q]]), "keep_pct": keep[0, q],
                "resized_pct": {str(size): few["resized"][0, i, :, q].mean() for i, size in enumerate(sizes)}})
        if home:
            report[g]["chosen_on_training_data"] = {
                "model": str(names[at_home[m].argmax()]), "keep_pct": home[g][1].mean(),
                "gain": gain_entries(home[g][-1], [sample[1][g][-1] for sample in samples], REPORTED_AT_HOME, sizes, tested)}
    report = {"groups": report}
    if data["setting"] in common.TAUGHT_BY_ONE:
        report["from_other_teachers"] = from_other_teachers(ways["resized"], data, groups, sizes)
    return report, single


def pooled_outcomes(cases):
    """How the gains of resized models follow what the law expected, over every trained copy, rater and draw of all settings of a structure.

    Models with one teacher each are left out. ``cases`` holds the second result of resized_for_a_rater for every (setting, structure).
    """
    pools = {}
    for (setting, structure), groups in cases.items():
        for group, by_size in groups.items() if setting not in common.TAUGHT_BY_ONE else ():
            pools.setdefault(structure, {}).setdefault(group, []).append(by_size)
    report = {}
    for structure, groups in pools.items():
        for group, parts in groups.items():
            shared = [size for size in parts[0] if all(size in part for part in parts)]
            joined = {size: [np.concatenate(x) for x in zip(*(part[size] for part in parts))] for size in shared}
            report.setdefault(structure, {})[group] = {"resized": {size: outcomes(*x[:2]) for size, x in joined.items()},
                                                       "by_expected_gain": {size: by_expected_gain(*x[:2]) for size, x in joined.items()},
                                                       "forecast": {size: forecast(*x) for size, x in joined.items()}}
    return report
