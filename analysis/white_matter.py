"""White matter lesions in brain scans from three scanners: changes of the raters' outlines and of the predictions."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from analysis import common, few_images, one_factor, predictions, references
from analysis.sizes import size_products
from redraw import law, lesions, levels, planar

SETTINGS = ("utrecht", "singapore", "ge3t")
OUTLINES = "white_matter_outlines.npz"


def score_path(scanner):
    return common.SCORES / "white_matter" / f"{scanner}.npz"


def score_case(outputs, outlines, spacing, pairs):
    """Score one scan.

    ``outputs`` holds the likeliest voxels of every run and their logits, ``outlines`` the masks of the raters, and
    ``spacing`` the distance between rows and between columns in mm. The Dice arrays are (run, rater), (run, redraw, rater pair)
    for the redrawn outlines and (rater, run, size) for the resized outputs. ``groups`` holds the number of lesion groups and
    their voxels as (rater pair, drawn by both or by one of the raters, 2). Areas are volumes in voxels.
    """
    drawn = outlines.reshape(len(outlines), -1)
    with_vote = np.concatenate((drawn, common.majority(outlines).reshape(1, -1)))
    volumes, factors = np.count_nonzero(with_vote, axis=1), np.exp(levels.GRID)
    masks = np.zeros((len(outputs), drawn.shape[1]), dtype=bool)
    for mask, (voxels, logits) in zip(masks, outputs):
        mask[voxels[logits >= 0]] = True
    predicted = np.count_nonzero(masks, axis=1)
    against = lambda voxels: lesions.dice(masks, predicted, voxels)

    redrawn, agreement, redrawn_volumes, groups = [], [], [], []
    for a, b in pairs:
        by_method, sizes = lesions.redraws(outlines[a], outlines[b], spacing)
        redrawn.append([against(voxels) for voxels in by_method.values()])
        agreement.append([lesions.dice(drawn[[b]], volumes[b], voxels)[0] for voxels in (np.flatnonzero(drawn[a]), *by_method.values())])
        redrawn_volumes.append([len(voxels) for voxels in by_method.values()])
        in_a, in_b = sizes.T > 0
        groups.append([(kind.sum(), sizes[kind].sum()) for kind in (in_a & in_b, ~in_b, ~in_a)])

    resized, by_probability, at_volume, at_volume_by_probability = [], [], [], []
    for mask, (voxels, logits) in zip(masks, outputs):
        curves, to_references = lesions.score_resized(mask.reshape(outlines.shape[1:]), with_vote, spacing, factors, volumes)
        resized.append(curves[:-1])
        at_volume.append(np.diagonal(to_references))
        # An empty output stays empty.
        to_volumes = volumes[:-1] / np.count_nonzero(mask) if mask.any() else np.ones(len(drawn))
        scores = law.dice_at_sizes_by_rank(logits, logits >= 0, drawn[:, voxels], np.concatenate((factors, to_volumes)), volumes[:-1])
        by_probability.append(scores[:, :len(factors)])
        at_volume_by_probability.append(np.diagonal(scores[:, len(factors):]))
    return {
        "native": np.stack([against(np.flatnonzero(mask)) for mask in drawn], axis=1),
        "redrawn": np.array(redrawn).transpose(2, 1, 0), "agreement": np.array(agreement).T, "redrawn_volumes": np.array(redrawn_volumes).T,
        "groups": np.array(groups), "prediction_areas": predicted, "reference_areas": volumes[:-1], "common_areas": volumes[-1],
        "resized": np.stack(resized, axis=1), "ranked": np.stack(by_probability, axis=1),
        "rater_size": np.array(at_volume)[:, :-1], "common_matched": np.array(at_volume)[:, -1],
        "rater_size_by_probability": np.array(at_volume_by_probability)}


def score(scanner):
    """Score every model on the scans of one scanner."""
    path = common.ROOT / "data" / OUTLINES
    with np.load(path) as z:
        raters, some = z["raters"], z["scanners"] == scanner
        cases, spacings = z["cases"][some].tolist(), z["spacing_mm"][some]
    runs, pairs = common.list_runs("white_matter"), planar.ordered_pairs(len(raters))

    def one(case, spacing):
        outputs = [common.load_voxels(file, case) for _, _, file in runs]
        return score_case(outputs, common.load_outlines(path, case), tuple(spacing[1:].tolist()), pairs)

    with ThreadPoolExecutor(common.WORKERS) as pool:
        rows = list(pool.map(one, cases, spacings))
    common.save_npz(score_path(scanner), raters=raters, pairs=pairs, models=[run[0] for run in runs], seeds=[run[1] for run in runs],
                    voxel_mm3=spacings.prod(axis=1), **{name: np.stack([row[name] for row in rows]) for name in rows[0]})


def load():
    """The scores on every scanner and, under ``all``, those of the three together, in the layout of the analysis of the predictions."""
    settings = {}
    for scanner in SETTINGS:
        with np.load(score_path(scanner)) as z:
            settings[scanner] = {name: z[name] for name in z.files}
    same = ("raters", "pairs", "models", "seeds")
    first = settings[SETTINGS[0]]
    settings["all"] = {name: x if name in same else np.concatenate([part[name] for part in settings.values()]) for name, x in first.items()}
    for data in settings.values():
        data["setting"] = "white_matter"
        data["names"], data["run_models"] = common.model_index(data["models"])
        data["as_drawn"] = data["native"]
    return settings


def bootstrap_weights(strata, run_models):
    """How often every scan and every training run is drawn in each resample. Scans are resampled within their scanner."""
    rng = np.random.default_rng(common.BOOT_SEED)
    draw = lambda n: rng.multinomial(n, np.full(n, 1 / n), size=common.BOOT_COUNT)
    cases = [draw(n) for n in strata]
    seeds = np.empty((common.BOOT_COUNT, len(run_models)), dtype=int)
    for model in np.unique(run_models):
        keep = run_models == model
        seeds[:, keep] = draw(keep.sum())
    return cases, seeds


def agreement_of_raters(data, cases):
    """The volume on which two raters disagree that every redraw of the first leaves, in percent, and the lesions that both or only one of them drew.

    An outline that takes the total volume of the second rater grows where this rater drew more and shrinks where this
    rater drew less. ``cases`` are bootstrap weights of the scans.
    """
    (a, b), drawn = data["pairs"].T, data["reference_areas"]
    areas = np.concatenate((drawn[:, None, a], data["redrawn_volumes"]), axis=1)
    disputed = (areas + drawn[:, None, b]) * (1 - data["agreement"].astype(np.float64)) * data["voxel_mm3"][:, None, None]
    grows = np.sign(drawn[:, b] - drawn[:, a])[:, None]

    def left(counted):
        volume = (disputed * counted).sum(axis=2)                                   # scan, redraw
        value, resampled = (100 * v[..., 1:] / v[..., :1] for v in (volume.sum(axis=0), cases @ volume))
        return {method: {"value": value[k], "ci95": common.interval(resampled[:, k])} for k, method in enumerate(lesions.METHODS)}

    report = left(1)
    del report["lesion_size_position"]["ci95"]
    report["size"].update(where_b_is_larger=left(grows > 0)["size"], where_b_is_smaller=left(grows < 0)["size"])
    groups, found = data["groups"], {}
    for j, (first, second) in enumerate(data["raters"][data["pairs"]].tolist()):
        if first < second:
            found[f"{first}/{second}"] = {kind: {"groups": groups[:, j, k, 0].sum(), "volume_mm3": groups[:, j, k, 1] @ data["voxel_mm3"]}
                                          for k, kind in enumerate(("both", "only_a", "only_b"))}
    return {"disagreement_left_pct": report, "lesion_groups": found}


REPORTED = [lesions.METHODS.index(method) for method in ("size", "lesion_size", "lesion_all", "presence")]


def gaps(data, weights):
    """What the redraws reproduce of the changes of the gaps between models from one rater to another."""
    pairs, k = data["pairs"], len(data["raters"])
    everything = np.ones(len(data["names"]), dtype=bool), np.ones(k, dtype=bool)
    redrawn = data["redrawn"][:, :, REPORTED]
    scores = (100 * np.concatenate((data["native"], redrawn.reshape(*redrawn.shape[:2], -1)), axis=2)).astype(np.float64)

    def shares(some):
        table = planar.weighted_tables(scores, data["run_models"], *some)
        native, drawn = table[..., :k], table[..., k:].reshape(*table.shape[:-1], len(REPORTED), len(pairs))
        return references.shares(*references.gaps_of_pairs(native, drawn, pairs, *everything))

    point, boot = shares(common.equal_weights(data))[0], np.concatenate([shares(block) for block in common.blocks(weights)])
    return {lesions.METHODS[method]: {"share_pct": point[i], "share_ci95_pct": common.interval(boot[:, i])} for i, method in enumerate(REPORTED)}


VERSIONS = {"as_drawn": ("gap_rms_pp", "loss_max_pp", "loss_max_ci95_pp", "scores_pct", "stretch_pct", "stretch_ci95_pct"),
            "rater_size": ("loss_max_pp", "left_pct", "left_ci95_pct"), "rater_size_by_probability": ("left_pct", "left_ci95_pct")}
GAINS = {**dict.fromkeys(("resized", "resized_by_probability", "resized_in_either_order"), ("few", "ci95")), "best_model": ("all_images",)}


def matched_scores(data, groups):
    """Dice with the majority vote of outputs that have its total volume, and how large the outputs are beside it."""
    sizes = np.log(data["prediction_areas"].sum(axis=0) / data["common_areas"].sum())
    dice = common.mean_table(data["common_matched"][..., None].astype(np.float64), data["run_models"])[:, 0]
    models = {name: {"matched_dice_pct": dice[i], "size_relative_to_reference": np.exp(sizes[data["run_models"] == i].mean())}
              for i, name in enumerate(data["names"].tolist())}
    return {group: {"models": {name: models[name] for name in data["names"][m].tolist()}} for group, (m, _) in groups.items()}


def summarize_setting(data, groups, weights, strata):
    """The report of one scanner or of all, and the tables of one_factor."""
    run_models, mm3 = data["run_models"], data["voxel_mm3"][:, None]
    # Voxels differ between scanners, so total volumes are in cubic millimeters.
    volumes = {**data, **{name: data[name] * mm3 for name in ("reference_areas", "prediction_areas")}}
    found = one_factor.one_factor(volumes, by_probability=True)
    products = size_products(data["native"], volumes["prediction_areas"], volumes["reference_areas"], run_models, groups)
    law_of_gaps = one_factor.gap_law(found, groups)
    resized, _ = few_images.resized_for_a_rater(data, groups, weights, reported=GAINS)
    # One row per model and rater, all raters of the first model first.
    rows = [{"median_area_ratio": ratio, "mean_dice_pct": dice, "size_by_probability": {"gain_pp": gain}}
            for ratio, dice, gain in zip(*(found[name].ravel() for name in ("median_ratio", "mean_dice_pct", "gain_by_probability")))]
    return {
        "cases": len(data["native"]), "models": data["names"].tolist(), "gaps": gaps(data, weights),
        "rater_agreement": agreement_of_raters(data, np.concatenate(bootstrap_weights(strata, np.zeros(1, dtype=int))[0], axis=1)),
        "size_product": {group: common.pick(x, "expected_rms_pp", "actual_rms_pp") for group, x in products.items()},
        "changed_predictions": predictions.changed_predictions(data, groups, weights, VERSIONS), "matched_scores": matched_scores(data, groups),
        "size_mismatch": {"rows": rows},
        "gap_law": {group: {"expected": {"size": common.pick(x["expected"]["size"], "correlation")}} for group, x in law_of_gaps.items()},
        "resized_for_a_rater": {group: common.pick(x, "gain") for group, x in resized["groups"].items()}}, found


def by_training_scanner(data, scanner, groups, weights):
    """How far apart models from one scanner lie in size and how much their gaps change, beside models that learned from other scanners."""
    def readings(some):
        scores = np.concatenate((100 * data["native"].astype(np.float64), data["prediction_areas"][..., None]), axis=2)
        table = planar.weighted_tables(scores, data["run_models"], *some)
        found = {}
        for name in SETTINGS:
            native, volumes = np.split(table[:, groups[name][0]], [len(data["raters"])], axis=2)
            found[name] = {"model_max_min": (volumes.max(axis=1) / volumes.min(axis=1))[:, 0], "actual_rms": law.gap_change(native),
                           "interaction_rms": planar.interaction_rms(native)}
            found[name]["log_model_max_min"] = np.log(found[name]["model_max_min"])
        return found

    point, boot = readings(common.equal_weights(data)), readings(weights)
    others = [name for name in SETTINGS if name != scanner]
    unseen_minus_seen = {name: np.mean([boot[other][name] for other in others], axis=0) - boot[scanner][name]
                         for name in ("interaction_rms", "log_model_max_min")}
    return {"trained_on": {name: {key: {"value": x[key][0]} for key in ("model_max_min", "actual_rms")} for name, x in point.items()},
            "unseen_minus_seen": {"mean_unseen": {name: {"ci95": common.interval(values)} for name, values in unseen_minus_seen.items()}}}


def check_law(found):
    """How the gains from one factor follow the law on every scanner and over several of them.

    The order by probability was chosen on five models on the scanner in Singapore, so the other two scanners also stand alone.
    """
    rows = {scanner: one_factor.members(found[scanner], (slice(None), slice(None))) for scanner in SETTINGS}
    pools = {**rows, "without_singapore": one_factor.pool([rows["utrecht"], rows["ge3t"]]), "all_scanners": one_factor.pool(list(rows.values()))}
    return {name: {**{kind: one_factor.below_the_limit(some, kind) for kind in ("size_by_median", "size_by_probability")},
                   "right_among_added_pct": one_factor.right_where_needed(some)} for name, some in pools.items()}


def summarize():
    settings = load()
    names, raters, run_models = (settings["all"][name] for name in ("names", "raters", "run_models"))
    trained_on, everyone = np.array([name.split("/")[0] for name in names]), np.ones(len(raters), dtype=bool)
    shared = common.member_groups("white_matter", names, raters)
    groups = {**shared, **{scanner: (trained_on == scanner, everyone) for scanner in SETTINGS}}
    counts = [len(settings[scanner]["native"]) for scanner in SETTINGS]
    cases, seeds = bootstrap_weights(counts, run_models)
    weights = {**{scanner: (some, seeds) for scanner, some in zip(SETTINGS, cases)}, "all": (np.concatenate(cases, axis=1), seeds)}
    strata = {**{scanner: [n] for scanner, n in zip(SETTINGS, counts)}, "all": counts}
    reports, found = {}, {}
    for name, data in settings.items():
        reports[name], found[name] = summarize_setting(data, shared if name == "all" else groups, weights[name], strata[name])
    return {"wmh_reference_change": {
        "settings": reports, "training": {scanner: by_training_scanner(settings[scanner], scanner, groups, weights[scanner]) for scanner in SETTINGS},
        "law": check_law(found)}}
