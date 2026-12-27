"""Expected and actual changes of the gaps between models on three organs in abdominal CT, and what an output gains from the volume of a rater."""
import numpy as np
from scipy.stats import spearmanr

from analysis import common, sizes
from redraw import levels

ORGANS = ("pancreas", "kidney", "liver")
SETTING = "organs"
# Volumes that differ by a tenth to a half.
OFF_BY = (1.1, 1.5)


def load():
    """The scores of all training runs, saved with the runs, with the organ as the last axis.

    dice and dice_at_rater_volume are (patient, run, rater, organ), volumes (patient, run, organ), and rater_volumes
    (patient, rater, organ). For dice_at_rater_volume, the output is the voxels that the model finds most probable, as many as the
    rater drew. Volumes are shares of the scan.
    """
    runs = common.list_runs(SETTING)
    parts = {name: [] for name in ("dice", "dice_at_rater_volume", "volumes")}
    for _, _, path in runs:
        with np.load(path) as z:
            for name, values in parts.items():
                values.append(z[name].astype(np.float64))
            rater_volumes = z["rater_volumes"].astype(np.float64)
    return {**{name: np.stack(values, axis=1) for name, values in parts.items()}, "rater_volumes": rater_volumes, "models": [run[0] for run in runs]}


def summarize_organ(data, k):
    drawn = (data["rater_volumes"][..., k] > 0).all(axis=1)          # A rater left the organ out in some patients.
    dice, matched, volumes, rater_volumes = (data[name][drawn][..., k] for name in ("dice", "dice_at_rater_volume", "volumes", "rater_volumes"))
    models, run_models = common.model_index(data["models"])
    groups = common.member_groups(SETTING, models, range(dice.shape[2]))
    products, at_rater_volume = (sizes.size_products(d, volumes, rater_volumes, run_models, groups) for d in (dice, matched))
    table = sizes.by_model(dice, run_models)
    for group, (m, r) in groups.items():
        products[group].update(mean_dice_pct=100 * table[m][:, r].mean(), rms_with_volumes_matched_pp=at_rater_volume[group]["actual_rms_pp"])

    x = np.log(rater_volumes)[:, None] - np.log(volumes)[..., None]
    expected = levels.coefficient(table.mean(axis=1)[run_models])[:, None] / 2 * x**2
    ratio = np.exp(np.abs(x))
    off = (ratio >= OFF_BY[0]) & (ratio < OFF_BY[1])
    medians = np.median(x, axis=0)
    typical = np.exp([medians[run_models == i].mean(axis=0) for i in range(len(models))])
    return {"patients": int(drawn.sum()), "patients_left_out": int((~drawn).sum()), "groups": products,
            "gain": {"off_by_a_tenth": {"expected_gain_pp": expected[off].mean(), "gain_pp": 100 * (matched - dice)[off].mean()},
                     "median_ratio_of_a_model_and_a_rater": [typical.min(), typical.max()]}}


def rank_correlations(rows):
    """How well the law, and each spread alone, rank the actual changes over many settings."""
    of = lambda name: [row[name] for row in rows]
    return {"rows": len(rows), "rank_correlation_with_actual": {
        name: float(spearmanr(of(name), of("actual_rms_pp"))[0]) for name in ("expected_rms_pp", "model_spread", "rater_spread")}}


def summarize():
    data = load()
    organs = {organ: summarize_organ(data, k) for k, organ in enumerate(ORGANS)}
    # Models taught by one rater each were trained later to test the law.
    others = [sizes.expected_changes(s, t) for s in (*common.EYES, *common.SKIN) if s != "riga_taught" for t in common.structures(s)]
    return {"abdominal_ct": {"organs": organs, "agreement_with_eye_and_skin": {
        group: rank_correlations([block["groups"][group] for block in (*others, *organs.values())]) for group in ("all", "no_failed")}}}
