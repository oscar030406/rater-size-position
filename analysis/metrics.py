"""Repeat the exchange of size and position, and of shape, with overlap and surface metrics."""
from concurrent.futures import ThreadPoolExecutor
import math

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from analysis import common
from analysis.steps import shares_both_ways
from redraw import planar

SETTINGS = [setting for setting in common.EYES if setting not in common.TAUGHT_BY_ONE]
MAX_IMAGES = 200
TOLERANCES = (1, 2, 3)                          # of the normalized surface Dice, in pixels
METRICS = ("dice", "iou", "assd", "hd95", *(f"nsd_{t}px" for t in TOLERANCES))


def score_path(setting, structure):
    return common.SCORES / "metrics" / f"{setting}__{structure}.npz"


def surfaces(masks):
    """The pixels of every surface, and the distance of every pixel to every surface."""
    edges = [mask ^ binary_erosion(mask) for mask in masks]
    return [np.flatnonzero(edge) for edge in edges], np.array([distance_transform_edt(~edge).ravel() for edge in edges])


def directed(points, distances):
    """Sum, 95th percentile, and counts within every tolerance of the distances from one stack of surfaces to another, as (value, from, to)."""
    rows = []
    for index in points:
        d = distances[:, index]
        rows.append([d.sum(axis=1), np.percentile(d, 95, axis=1), *((d <= t).sum(axis=1) for t in TOLERANCES)])
    return np.array(rows).transpose(1, 0, 2)


def all_metrics(predictions, references):
    """Score every mask of one stack against every mask of another, as (metric, prediction, reference).

    A surface is what a 4-connected erosion removes. The mean distance pools both surfaces, and the 95th percentile is the
    larger of the two directions. If only one of two masks is empty, both distances equal the diagonal of the image and the
    overlaps are zero.
    """
    diagonal = math.hypot(*predictions.shape[1:])
    crop = planar.region(planar.box_of(predictions.any(axis=0) | references.any(axis=0)))
    p, r = predictions[(slice(None), *crop)], references[(slice(None), *crop)]
    total = p.sum(axis=(1, 2))[:, None] + r.sum(axis=(1, 2))
    hit = p.reshape(len(p), -1).astype(np.float32) @ r.reshape(len(r), -1).astype(np.float32).T
    out = np.empty((len(METRICS), len(p), len(r)))
    both_empty = total == 0
    out[0] = np.where(both_empty, 100, 200 * hit / np.maximum(total, 1))
    out[1] = np.where(both_empty, 100, 100 * hit / np.maximum(total - hit, 1))
    out[2:4] = np.where(both_empty, 0, diagonal)
    out[4:] = np.where(both_empty, 100, 0)
    filled = [np.flatnonzero(masks.any(axis=(1, 2))) for masks in (p, r)]
    if not all(map(len, filled)):
        return out

    (p_points, p_distances), (r_points, r_distances) = (surfaces(masks[keep]) for masks, keep in zip((p, r), filled))
    there, back = directed(p_points, r_distances), directed(r_points, p_distances).transpose(0, 2, 1)
    count = np.array([len(x) for x in p_points])[:, None] + np.array([len(x) for x in r_points])
    both = np.ix_(*filled)
    out[2][both] = (there[0] + back[0]) / count
    out[3][both] = np.maximum(there[1], back[1])
    for k in range(len(TOLERANCES)):
        out[4 + k][both] = 100 * (there[2 + k] + back[2 + k]) / count
    return out


def score(setting):
    """Every metric against every rater, and against the first rater of every pair with the size and position of the second.

    At most 200 evenly spaced images are scored, without those in which a rater drew nothing.
    """
    raters, masks, runs, images = common.load_setting(setting)
    images = images[::math.ceil(len(images) / MAX_IMAGES)]
    masks, predictions = masks[images], common.load_predictions(runs, images)
    pairs = planar.ordered_pairs(len(raters))
    for j, structure in enumerate(common.structures(setting)):
        def one(i):
            outlines = common.unpack(masks[i, :, j])
            return all_metrics(common.unpack(predictions[i, :, j]), np.concatenate((outlines, planar.redraw_pairs(outlines, pairs))))

        filled = np.flatnonzero(masks[:, :, j].any(axis=(2, 3)).all(axis=1))
        with ThreadPoolExecutor(common.WORKERS) as pool:
            scores = np.stack(list(pool.map(one, filled)))
        common.save_npz(score_path(setting, structure), raters=raters, models=[run[0] for run in runs], pairs=pairs,
                        scores=scores.transpose(0, 2, 1, 3).astype(np.float32))


def summarize_structure(setting, structure):
    with np.load(score_path(setting, structure)) as z:
        scores, pairs, raters = z["scores"], z["pairs"], z["raters"]
        models, run_models = common.model_index(z["models"])
    tables = common.mean_table(scores.astype(np.float64), run_models)             # model, metric, reference
    report = {}
    for group, members in common.shared_groups(setting, models, raters).items():
        report[group] = {"all_images": {}}
        for k, metric in enumerate(METRICS):
            shares = shares_both_ways(*np.split(tables[:, k], [len(raters)], axis=1), pairs, *members)
            report[group]["all_images"][metric] = {"redraws": {step: {"share_pct": value} for step, value in shares.items()}}
    return {"groups": report}


def summarize():
    return {"other_metrics": {"settings": {s: {t: summarize_structure(s, t) for t in common.STRUCTURES} for s in SETTINGS}}}
