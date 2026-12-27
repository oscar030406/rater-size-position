"""Check the square law on simulated outlines whose mismatch in size, position or elongation is known, the first two also in three dimensions."""
from functools import cache
from typing import NamedTuple

import numpy as np
from scipy.special import sph_harm_y

from redraw.levels import coefficient

DIRECTIONS = 2048
HEIGHTS, AROUND = 48, 96               # directions on the sphere: Gauss points along the axis, equal steps around it
IMAGES = 400
SEED = 20261223
# The errors are waves along the outline. One wave would move it and none would resize it. On the sphere they are the harmonics of the same degrees.
WAVES = range(2, 9)
PEAKS = (.94, .88, .80)
MISMATCHES = (.1, .2, .5)
ANGLES = 2 * np.pi * np.arange(DIRECTIONS) / DIRECTIONS


class Space(NamedTuple):
    dimensions: int
    weights: np.ndarray                 # of the directions, adding up to one
    toward: np.ndarray                  # cosine of the angle between every direction and the one in which outlines are moved
    waves: np.ndarray                   # (wave, direction), with squares that add up to one in every direction


@cache
def circle():
    waves = np.array(WAVES)[:, None] * ANGLES
    return Space(2, np.full(DIRECTIONS, 1 / DIRECTIONS), np.cos(ANGLES), np.concatenate((np.cos(waves), np.sin(waves))) / np.sqrt(len(WAVES)))


@cache
def sphere():
    height, weight = np.polynomial.legendre.leggauss(HEIGHTS)
    polar, turn = (x.ravel() for x in np.meshgrid(np.arccos(height), 2 * np.pi * np.arange(AROUND) / AROUND, indexing="ij"))
    waves = [part(sph_harm_y(degree, order, polar, turn)) * np.sqrt(4 * np.pi * (2 if order else 1))
             for degree in WAVES for order in range(degree + 1) for part in ((np.real, np.imag) if order else (np.real,))]
    return Space(3, np.repeat(weight / 2 / AROUND, AROUND), np.cos(polar), np.array(waves) / np.sqrt(len(waves)))


def random_errors(spread, images, rng, space):
    """Smooth errors of the log area or volume in every direction, normal with mean zero and the given standard deviation."""
    return spread * rng.standard_normal((images, len(space.waves))) @ space.waves


def reference(space, distance=0.0):
    """The unit circle or ball with its center at this distance from the origin, as radii seen from the origin."""
    return distance * space.toward + np.sqrt(1 - distance**2 * (1 - space.toward**2))


def ellipse(log_axis_ratio):
    """The ellipse with the area of the unit circle and this log ratio of its axes, as radii."""
    return 1 / np.sqrt(np.cosh(log_axis_ratio) - np.sinh(log_axis_ratio) * np.cos(2 * ANGLES))


def mean_dice(radii, reference, space):
    """Mean Dice over images of outlines given by their radii in all directions."""
    predicted, drawn = radii**space.dimensions, reference**space.dimensions
    return float((2 * np.minimum(predicted, drawn) @ space.weights / (predicted @ space.weights + drawn @ space.weights)).mean())


def losses(peak, rng, space):
    """Dice lost by outlines that are resized or moved, or in the plane stretched, against the law, in points."""
    n = space.dimensions
    radii = np.exp(random_errors(np.sqrt(2 * np.pi) * (1 - peak), IMAGES, rng, space) / n)
    radii /= (radii**n @ space.weights).mean()**(1 / n)
    best = mean_dice(radii, reference(space), space)
    lost = lambda radii, drawn: 100 * (best - mean_dice(radii, drawn, space))
    rows = []
    for x in MISMATCHES:
        expected = coefficient(best) / 2 * x**2
        enlarged, shrunk = (lost(radii * np.exp(sign * x / n), reference(space)) for sign in (1, -1))
        # The law gives a shift d the same cost as a log ratio x if n(d/r)^2 = x^2. Moving the reference moves the outlines the other way.
        row = {"log_area_ratio" if n == 2 else "log_volume_ratio": x, "expected_loss_pp": expected, "loss_when_enlarged_pp": enlarged,
               "loss_when_shrunk_pp": shrunk, "expected_over_resized": expected / ((enlarged + shrunk) / 2),
               "expected_over_moved": expected / lost(radii, reference(space, x / np.sqrt(n)))}
        if n == 2:
            # A log ratio e of the two axes costs as much as a log ratio x of the areas if e^2/2 = x^2.
            row["expected_over_stretched"] = expected / lost(radii, ellipse(np.sqrt(2) * x))
        rows.append(row)
    return {"dice_at_equal_size_and_position_pct": 100 * best, "mismatches": rows}


def summarize():
    found = {}
    for name, space in (("peaks", circle()), ("peaks_in_three_dimensions", sphere())):
        rng = np.random.default_rng(SEED)
        found[name] = [losses(peak, rng, space) for peak in PEAKS]
    return {"simulated_outlines": found}
