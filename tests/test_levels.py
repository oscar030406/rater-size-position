import numpy as np
import pytest

from redraw import levels, planar


def circle(radius, y=100, x=100, size=200):
    yy, xx = np.mgrid[:size, :size]
    return (yy - y)**2 + (xx - x)**2 <= radius**2


def test_levels_match_counts_on_masks_of_every_size():
    """Scores come from cumulative counts. They must equal those of masks drawn one by one, also for empty masks."""
    rng = np.random.default_rng(3)
    empty = np.zeros((200, 200), dtype=bool)
    predictions = np.stack([circle(30, 95, 105) ^ (rng.random((200, 200)) < .02), circle(44, 120, 90), empty])
    references = np.stack([circle(35, 90, 100), circle(60, 170, 60), empty])
    factors = np.exp(np.stack([np.r_[0, levels.GRID[::8] + shift] for shift in (0, .3, -.2)]))
    factors[0, -1] = 0
    dice, reached = levels.score_levels(predictions, references, factors)
    for r, reference in enumerate(references):
        order = levels.size_order(reference)
        for k, factor in enumerate(factors[r]):
            mask = reference if k == 0 else empty
            if k and order is not None and factor:
                area = min(round(reference.sum() * factor), order.size)
                mask = order <= np.sort(order, axis=None)[area - 1]
            assert reached[r, k] == mask.sum()
            both = (predictions & mask).sum(axis=(1, 2)).astype(float)
            assert np.array_equal(dice[:, r, k], planar.dice_from_counts(both, predictions.sum(axis=(1, 2)) + mask.sum()))


def test_concentric_circles_change_at_the_geometric_mean():
    """Nested circles of areas A < B score equally when the area of the reference is sqrt(A * B)."""
    models, reference = np.stack([circle(r) for r in (30, 40, 54)]), circle(38)
    dice, _ = levels.score_levels(models, reference[None], np.exp(levels.GRID)[None])
    winner, last, crossings = levels.first_places(dice[:, 0].astype(float), levels.GRID)
    logs = np.log(models.sum(axis=(1, 2)) / reference.sum())
    assert winner[np.r_[last, -1]].tolist() == [0, 1, 2]
    assert crossings == pytest.approx((logs[1:] + logs[:-1]) / 2, abs=.05)


def test_first_place_can_return_and_crossings_are_interpolated():
    table = np.stack((np.array([1., -3, 1, 1, -1]), np.zeros(5)))
    winner, last, crossings = levels.first_places(table, np.arange(5.))
    assert winner.tolist() == [0, 1, 0, 0, 1] and last.tolist() == [0, 1, 3]
    assert crossings == pytest.approx([.25, 1.75, 3.5])


def test_contested_pixels_match_a_count_by_hand():
    """The signs, and the order of seeds, model pairs, steps and rater pairs, are easy to swap."""
    rng = np.random.default_rng(6)
    predictions = np.stack([[circle(r + s, 98 + s, 100 + m) ^ (rng.random((200, 200)) < .01) for m, r in enumerate((30, 41, 36))] for s in range(2)])
    references = np.stack([circle(33, 90, 97), circle(45) & (np.mgrid[:200, :200][0] > 80), np.zeros((200, 200), bool)])
    pairs = planar.ordered_pairs(3)
    net, gross = levels.contested_pixels(predictions, references, pairs)
    assert net.shape == gross.shape == (2, 3, 2, 6)
    signed = predictions.astype(int)
    for k, (a, b) in enumerate(pairs):
        middle = planar.redraw(references[a], references[b], "size_position").astype(int)
        for q, (m, n) in enumerate(((0, 1), (0, 2), (1, 2))):
            for t, step in enumerate((middle - references[a], references[b] - middle)):
                product = (signed[:, m] - signed[:, n]) * step
                assert np.array_equal(net[:, q, t, k], product.sum(axis=(1, 2)))
                assert np.array_equal(gross[:, q, t, k], np.abs(product).sum(axis=(1, 2)))


def test_others_vote_ignores_the_new_rater():
    rng = np.random.default_rng(8)
    for count in (5, 6):
        masks = rng.random((count, 9, 9)) < .5
        votes = levels.others_vote(masks)
        for b in range(count):
            assert np.array_equal(votes[b], np.delete(masks, b, axis=0).mean(axis=0) >= .5)


def test_size_product_takes_differences_over_all_pairs():
    """A table that follows the law exactly gives a ratio of one, and the spreads are those of a loop over pairs."""
    models, raters = np.array([.2, -.1, .4]), np.array([-.3, .1, .5, .2])
    centered = np.outer(models - models.mean(), raters - raters.mean())
    got = levels.size_product(.8 + levels.coefficient(.8) / 100 * centered, np.exp(models), np.exp(raters))
    typical = lambda x: np.sqrt(np.mean([(x[a] - x[b])**2 for a, b in planar.ordered_pairs(len(x))]))
    assert got["model_spread"] == pytest.approx(typical(models)) and got["rater_spread"] == pytest.approx(typical(raters))
    assert got["c0_pp"] == pytest.approx(100 / (2 * np.pi * .2))
    assert got["actual_over_expected"] == pytest.approx(1)
