"""How close the outlines are to circles and ellipses, and whether raters and models differ in how elongated they draw."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from analysis import common, references
from redraw import planar
from redraw.levels import coefficient
from redraw.volume import ball_dice

# The settings that between them hold every image of the eye once.
ALL_IMAGES = ("refuge", "refuge_source", "refuge_to_chaksu", "riga")


def score_path(setting, structure):
    return common.SCORES / "outlines" / f"{setting}__{structure}.npz"


def ellipse_dice(mask):
    """Dice of a mask with the ellipse of the same center and number of pixels whose axes have the directions and the ratio
    of those of its second moments."""
    points = np.stack(np.nonzero(mask))
    n = points.shape[1]
    center = points.mean(axis=1)
    # A pixel is a unit square, which adds 1/12 to the variance along each axis.
    inverse = np.linalg.inv(np.cov(points, bias=True) + np.eye(2) / 12)
    margin = (np.ptp(points, axis=1) + 2) // 2
    low, high = np.maximum(points.min(axis=1) - margin, 0), np.minimum(points.max(axis=1) + margin + 1, mask.shape)
    y, x = np.mgrid[low[0]:high[0], low[1]:high[1]]
    dy, dx = y - center[0], x - center[1]
    distance = inverse[0, 0] * dy**2 + 2 * inverse[0, 1] * dy * dx + inverse[1, 1] * dx**2
    nearest = np.argpartition(distance, n - 1, axis=None)[:n]
    return mask[low[0]:high[0], low[1]:high[1]].ravel()[nearest].sum() / n


def circle_dice(mask):
    """Dice of a mask with the circle that has its center and area. An empty mask is its own circle."""
    return ball_dice(mask) if mask.any() else 1


def score(setting):
    """Dice of every outline with its circle and its ellipse. On the eye, also the elongation of every outline and prediction."""
    _, masks, runs, images = common.load_setting(setting)
    eye = setting in common.EYES
    predictions = common.load_predictions(runs, images) if eye else None
    for j, structure in enumerate(common.structures(setting)):
        def one(i):
            outlines = common.unpack(masks[i, :, j])
            found = {"circles": [circle_dice(mask) for mask in outlines],
                     "ellipses": [ellipse_dice(mask) if mask.any() else np.nan for mask in outlines]}
            if eye:
                found.update(majority_circles=circle_dice(common.majority(outlines)), of_raters=planar.elongation(outlines),
                             of_runs=planar.elongation(common.unpack(predictions[i, :, j])))
            return found

        with ThreadPoolExecutor(common.WORKERS) as pool:
            rows = list(pool.map(one, range(len(images))))
        common.save_npz(score_path(setting, structure), images=images, **{name: np.stack([row[name] for row in rows]) for name in rows[0]})


def load(setting, structure):
    with np.load(score_path(setting, structure)) as z:
        return {name: z[name] for name in z.files}


def beside_the_circle(matched, circles):
    """How well the outlines of other raters fit a rater's once they have its size and position, beside a circle that has them.

    ``matched`` is (image, ordered pair of raters), the Dice of the first rater of a pair, redrawn for the second, with the second.
    ``circles`` is (image, rater), the Dice of every rater with the circle of the same center and area. The interval is over images.
    """
    others, circle = (100 * x.mean(axis=1, dtype=np.float64) for x in (matched, circles))
    difference = others - circle
    images, _ = common.bootstrap_weights(len(difference), np.zeros(1, dtype=int))
    return {"other_raters_pct": float(others.mean()), "circle_pct": float(circle.mean()),
            "difference_pp": {"value": float(difference.mean()), "ci95": common.interval(images @ difference / len(difference))}}


def share_of_extremes(areas, raters):
    """Percent of the images, rows of areas, in which each rater draws the largest and the smallest outline. A tie counts for every rater in it."""
    return {name: {str(r): float(100 * share) for r, share in zip(raters, (areas == limit).mean(axis=0))}
            for name, limit in (("largest", areas.max(axis=1, keepdims=True)), ("smallest", areas.min(axis=1, keepdims=True)))}


def percentiles(ellipses):
    return {f"p{q}": float(np.nanpercentile(100 * ellipses, q)) for q in (10, 50, 90)}


def summarize_shape():
    outlines, circles, beside, extremes, drawn_with = {}, {}, {}, {}, {tool: {} for tool in ("T1", "T2", "T3")}
    for setting, structure in ((s, t) for s in (*common.EYES, *common.SKIN) for t in common.structures(s) if s not in common.TAUGHT_BY_ONE):
        own, data = load(setting, structure), references.load(setting, structure)
        raters, on_skin = data["raters"].tolist(), setting in common.SKIN
        name = setting.replace("_", "/", 1) if on_skin else f"{setting}/{structure}"
        circles[name] = {} if on_skin else {"majority": float(100 * own["majority_circles"].mean())}
        circles[name].update(zip(raters, (100 * own["circles"].mean(axis=0)).tolist()))
        beside[name] = beside_the_circle(data["agreement"][:, 1 + planar.METHODS.index("size_position")], own["circles"])
        if setting in ALL_IMAGES:
            outlines[name] = percentiles(own["ellipses"])
            extremes[name] = share_of_extremes(data["reference_areas"], raters)
        for tool, values in zip(raters, own["ellipses"].T if on_skin else ()):
            drawn_with[tool].update(zip(own["images"].tolist(), values))       # an image can be in two pairs of tools
    outlines.update({f"skin/{tool}": percentiles(np.array(list(found.values()))) for tool, found in drawn_with.items()})
    return {"outlines": outlines, "circles": {"references": circles}, "beside_the_circle": {"raters": beside}, "extremes": {"raters": extremes}}


def typical_difference(values):
    """Root mean square distance between the rows of values, over all pairs of rows."""
    u, v = np.triu_indices(len(values), k=1)
    return float(np.sqrt(np.square(values[u] - values[v]).sum(axis=-1).mean()))


def shape_by_elongation(native, matched, of_models, of_raters, pairs, models, raters):
    """What the change of shape does to the gaps between models, beside what the square law expects from the mean elongations.

    ``native`` is (model, rater) and ``matched`` (model, pair) in points, scored after the change of size and position.
    ``of_models`` and ``of_raters`` are vectors as in planar.elongation. To the law, half the squared distance between two
    elongations counts like the square of a log ratio of areas. A gap therefore changes by half of the usual coefficient times
    the product of two differences in elongation, one between the models and one between the raters.
    """
    whole, first_step = references.gaps_of_pairs(native, matched[:, None], pairs, models, raters)
    moved = whole - first_step[0]
    a, b = pairs[raters[pairs].all(axis=1)].T
    u, v = np.triu_indices(models.sum(), k=1)
    of_gaps = of_models[models][u] - of_models[models][v]
    actual = moved[:, u] - moved[:, v]
    expected = coefficient(native[models][:, raters].mean() / 100) / 2 * (of_raters[b] - of_raters[a]) @ of_gaps.T
    return {"expected_rms_pp": planar.rms(expected), "shape_rms_pp": planar.rms(actual),
            "correlation": np.corrcoef(actual.ravel(), expected.ravel())[0, 1]}


def summarize_elongation(setting, structure):
    data, own = references.load(setting, structure), load(setting, structure)
    models, run_models = common.model_index(data["models"])
    of_model = lambda i: run_models == i
    native, matched = (common.mean_table(x, run_models) for x in (data["native"], data["redrawn"][:, :, planar.METHODS.index("size_position")]))
    # An empty prediction has no elongation and does not enter the mean.
    of_models = np.stack([np.nanmean(own["of_runs"][:, of_model(i)], axis=(0, 1)) for i in range(len(models))])
    of_raters = np.nanmean(own["of_raters"], axis=0)
    totals = data["prediction_areas"].sum(axis=0)
    model_sizes = np.log([[totals[of_model(i)].mean()] for i in range(len(models))])
    rater_sizes = np.log(data["reference_areas"].sum(axis=0))[:, None]
    report = {}
    for group, (m, r) in common.shared_groups(setting, models, data["raters"]).items():
        found = {"between_models": typical_difference(of_models[m]), "between_raters": typical_difference(of_raters[r]),
                 **shape_by_elongation(native, matched, of_models, of_raters, data["pairs"], m, r)}
        report[group] = {**{name: {"value": float(value)} for name, value in found.items()},
                         "log_size_between_models": typical_difference(model_sizes[m]), "log_size_between_raters": typical_difference(rater_sizes[r])}
    return report


def summarize():
    return {"outline_shape": summarize_shape(),
            "elongation": {"settings": {s: {t: summarize_elongation(s, t) for t in common.STRUCTURES} for s in common.EYES}}}
