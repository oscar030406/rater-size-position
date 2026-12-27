"""Compare fine-tuning the kept model on five cups outlined by a new rater with resizing its outputs."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from analysis import common, few_images
from redraw import law

SETTINGS = ("refuge", "chaksu_to_refuge", "refuge_to_chaksu", "chaksu")
OUTLINED = 5                    # images that the new rater outlines
SEEDS = (0, 1, 2)
# The recipe and number of steps chosen in advance ran on five draws of outlined images, the others on the first draw.
FIXED, DRAWS = ("all_lr0.1", 100), 5
STEPS = (20, 50, 100, 200)
RECIPES = {"all_lr0.1": STEPS, "all_lr1": STEPS, "decoder_lr0.1": STEPS, "decoder_lr1": STEPS, "all_lr0.1_batchnorm": (100,)}
CELLS = [(recipe, step) for recipe, steps in RECIPES.items() for step in steps]
MEASURES = ("resized", "moved", "matched")


def score_folder(setting):
    return common.SCORES / "fine_tuning" / setting


def drawn_images(n):
    """The outlined images of every draw, the first of those on which the resizing measures sizes."""
    return few_images.subset_order(n, OUTLINED)[:DRAWS]


def score_outputs(outputs, references):
    """Scores of (image, height, width) masks against (image, rater, height, width) outlines.

    Returns ``resized``, the Dice at every size of GRID as (image, rater, size), ``moved``, the same after the mean offset
    between the centers has moved all outputs, and ``matched``, the (image, rater) Dice when every output takes the center
    and area of its reference.
    """
    outlines = [[np.nonzero(mask) for mask in row] for row in references]
    levels = [law.size_levels(mask) for mask in outputs]
    offsets = np.array([[law.center(mask) - law.center(output) for mask in row] for output, row in zip(outputs, references)])
    shifts = law.common_step(offsets.swapaxes(0, 1))
    curves = lambda steps: np.array([[law.dice_at_sizes(*level, outline, step) for outline, step in zip(row, steps)]
                                      for level, row in zip(levels, outlines)])
    resized, moved = curves(np.zeros_like(shifts)), curves(shifts)
    matched = np.array([[law.matched_dice(output, mask) for mask in row] for output, row in zip(outputs, references)], dtype=np.float32)
    return {"resized": resized, "moved": moved, "matched": matched}


def load(setting):
    """Scores of the kept model of every rater, and the raters.

    Before fine-tuning they are {measure: (rater, seed, image, ...)}, and after it {cell: {measure: (rater, seed, draw, image, ...)}}.
    """
    folder = score_folder(setting)
    # Files are named rater__model__seed__draw__recipe, with one kept model per rater.
    kept = dict(sorted({tuple(path.name.split("__")[:2]) for path in folder.glob("R*__s0__d0__*.npz")}))
    if not kept:
        raise FileNotFoundError(f"no scores in {folder}")

    def read(name):
        with np.load(folder / f"{name}.npz") as z:
            return {name: z[name] for name in (*MEASURES, "steps") if name in z}

    raters = list(kept)
    with np.load(folder / f"before__{kept[raters[0]]}__s0.npz") as z:
        columns = [z["raters"].tolist().index(rater) for rater in raters]
    olds = {(model, seed): read(f"before__{model}__s{seed}") for model in set(kept.values()) for seed in SEEDS}
    before = {measure: np.array([[olds[model, seed][measure][:, column] for seed in SEEDS] for model, column in zip(kept.values(), columns)])
              for measure in MEASURES}
    after = {}
    for recipe, steps in RECIPES.items():
        draws = range(DRAWS if recipe == FIXED[0] else 1)
        rows = [[[read(f"{rater}__{model}__s{seed}__d{draw}__{recipe}") for draw in draws] for seed in SEEDS] for rater, model in kept.items()]
        for step in steps:
            at = lambda x, measure: x[measure][x["steps"].tolist().index(step)]
            after[recipe, step] = {
                measure: np.array([[[at(x, measure) for x in by_draw if step in x["steps"]] for by_draw in by_seed] for by_seed in rows])
                for measure in MEASURES}
    return before, after, np.array(raters)


def means(scores, weights):
    """Mean scores in points as {name: (replicate, run)}, from {measure: (run, image, ...)}: as they are, at the size and at
    the shift and size that suit the scored images best, and with the center and area of every reference."""
    weights = weights / weights.sum(axis=1, keepdims=True)
    mean = {name: 100 * np.tensordot(weights, scores[name].astype(np.float64), (1, 1)) for name in MEASURES}
    return {"as_drawn": mean["resized"][..., law.AS_DRAWN], "best_size": mean["resized"].max(axis=-1), "best_shift": mean["moved"].max(axis=-1),
            "every_image": mean["matched"], "curves": mean["resized"]}


def gains(before, after, order, weights):
    """Gains in points over the kept model as it is, as {name: (replicate, rater, seed, draw)}.

    Outputs are resized by the factor with the highest mean Dice on the outlined images of a draw, which do not enter any
    score of that draw. The gain of fine-tuning splits into what disappears when the outputs before and after it share the
    best mean size, then the mean position too, and then the size and position in every image. The rest comes from shape.
    """
    raters, nearest, found = len(before["resized"]), law.nearest_first(before["resized"].shape[-1], law.AS_DRAWN), {}
    for d, chosen in enumerate(order[:after["resized"].shape[2]]):
        held_out = weights * ~np.isin(np.arange(weights.shape[1]), chosen)
        for r in range(raters):
            old, new = means({name: x[r] for name, x in before.items()}, held_out), means({name: x[r, :, d] for name, x in after.items()}, held_out)
            few = before["resized"][r][:, chosen].sum(axis=1)[:, nearest]
            at = nearest[few.argmax(axis=-1)]
            resized = old["curves"][:, np.arange(len(at)), at] - old["as_drawn"]
            tuned, size, shift, shape = (new[name] - old[name] for name in ("as_drawn", "best_size", "best_shift", "every_image"))
            parts = {"resized": resized, "fine_tuned": tuned, "fine_tuned_minus_resized": tuned - resized,
                     "from_size": tuned - size, "from_shift": size - shift, "from_every_image": shift - shape, "from_shape": shape}
            for name, value in parts.items():
                found.setdefault(name, {})[r, d] = value
    draws = after["resized"].shape[2]
    return {name: np.stack([np.stack([rows[r, d] for d in range(draws)], axis=-1) for r in range(raters)], axis=1) for name, rows in found.items()}


def summarize_setting(setting):
    before, after, raters = load(setting)
    n = before["matched"].shape[2]
    order = drawn_images(n)
    groups = {"all": np.ones(len(raters), dtype=bool)}
    if setting in common.EXTREME_RATERS:
        groups["core"] = ~np.isin(raters, common.EXTREME_RATERS[setting])
    cases, seeds = (w[:few_images.SUBSET_BOOT_COUNT] for w in common.bootstrap_weights(n, np.zeros(len(SEEDS), dtype=int)))
    draws = np.random.default_rng([few_images.SUBSET_SEED, 2]).multinomial(DRAWS, np.full(DRAWS, 1 / DRAWS), size=len(cases))

    def averaged(cell, cases, seeds, draws):
        """Gains as {name: (replicate, rater)}, averaged over training seeds and draws of outlined images."""
        seeds, draws = (w / w.sum(axis=1, keepdims=True) for w in (seeds, draws))
        return {name: np.einsum("brsd,bs,bd->br", x, seeds, draws) for name, x in gains(before, cell, order, cases).items()}

    ones = lambda count: np.ones((1, count))
    point, boot = averaged(after[FIXED], ones(n), ones(len(SEEDS)), ones(DRAWS)), averaged(after[FIXED], cases, seeds, draws)
    first_draw = {cell: averaged({name: x[:, :, :1] for name, x in scores.items()}, ones(n), ones(len(SEEDS)), ones(1))
                  for cell, scores in after.items()}
    fixed, grid = {}, {}
    for group, some in groups.items():
        fixed[group] = {name: {"mean_pp": x[0, some].mean()} for name, x in point.items()}
        for name in ("fine_tuned", "fine_tuned_minus_resized"):
            fixed[group][name]["ci95_pp"] = common.interval(boot[name][:, some].mean(axis=1))
        tuned = {cell: x["fine_tuned"][0, some].mean() for cell, x in first_draw.items()}
        grid[group] = {"best_minus_fixed": {"mean_pp": max(tuned.values()) - tuned[FIXED]},
                       "cells": [{"recipe": cell[0], "steps": cell[1], "from_shape": {"mean_pp": first_draw[cell]["from_shape"][0, some].mean()}}
                                 for cell in CELLS]}
    return {"fixed": fixed, "grid": grid}


def summarize():
    with ProcessPoolExecutor(common.WORKERS) as pool:
        return {"fine_tuning": {"settings": dict(zip(SETTINGS, pool.map(summarize_setting, SETTINGS)))}}
