"""Tests of the 2-D redraws on small synthetic masks."""
import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt

from redraw import planar


def ellipse(y, x, h, w):
    yy, xx = np.mgrid[:128, :145]
    return ((yy - y) / h)**2 + ((xx - x) / w)**2 <= 1


def tailed(y, x):
    """A disc with a thin tail to its right, which gains more than the disc when the outline moves outwards."""
    yy, xx = np.mgrid[:128, :145]
    return ellipse(y, x, 10, 10) | (np.abs(yy - y) <= 1) & (xx >= x) & (xx <= x + 45)


def center(mask):
    return np.argwhere(mask).mean(axis=0)


def dice(a, b):
    return planar.dice_from_counts(np.sum(a & b), np.sum(a) + np.sum(b))


@pytest.mark.parametrize("method", planar.METHODS)
def test_a_redraw_toward_itself_changes_nothing_and_empty_masks_stay_empty(method):
    mask = ellipse(25, 39, 30, 15)
    empty = np.zeros_like(mask)
    assert np.array_equal(planar.redraw(mask, mask, method), mask)
    assert not planar.redraw(empty, mask, method).any() and not planar.redraw(empty, empty, method).any()
    assert np.array_equal(planar.redraw(mask, empty, method), mask if method == "position" else empty)


def test_position_clips_instead_of_wrapping():
    source, target, expected = np.zeros((3, 8, 8), dtype=bool)
    source[1:6, 2:4] = target[0, 2:4] = expected[:3, 2:4] = True
    assert np.array_equal(planar.redraw(source, target, "position"), expected)


def test_masks_grow_by_distance_without_ties_and_into_bites_first():
    bite = ellipse(38, 70, 8, 7)
    mask = ellipse(40, 60, 19, 12) & ~bite
    order = planar.growth_order(mask, planar.box_of(mask)[::2])
    distance = np.where(mask, -distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1], distance_transform_edt(~mask))
    assert len(np.unique(order)) == order.size and (np.diff(distance.ravel()[order.ravel().argsort()]) >= -1e-9).all()
    assert np.array_equal(order < 0, mask)
    ring = distance == 1
    assert order[ring & bite].mean() < order[ring & (np.arange(mask.shape[1]) < 52)].mean()


@pytest.mark.parametrize("factor", [.03, .4, .97, 1.004, 1.5, 6.])
def test_resized_areas_are_exact_wherever_the_mask_lies(factor):
    mask = ellipse(40, 60, 19, 12) & ~ellipse(38, 70, 8, 7)
    drawn = planar.move_and_resize(mask, (0, 0), factor)
    assert drawn.sum() == round(mask.sum() * factor)
    assert np.array_equal(planar.move_and_resize(mask, (11, -9), factor), np.roll(drawn, (11, -9), axis=(0, 1)))


def test_an_outline_in_a_corner_can_grow_over_almost_the_whole_image():
    mask = np.zeros((256, 256), dtype=bool)
    mask[:3, :194] = True
    drawn = planar.move_and_resize(mask, (0, 0), 65_000 / mask.sum())
    assert drawn.sum() == 65_000 and not drawn[-1, -1]


def test_a_small_mask_can_fill_a_canvas_of_the_largest_size():
    y, x = np.mgrid[:planar.LARGEST_SIDE, :planar.LARGEST_SIDE]
    small, large = np.hypot(y - 700, x - 300) < 150, np.hypot(y - 500, x - 480) < 640
    drawn = planar.redraw(small, large, "size_position")
    assert drawn.sum() == large.sum()
    np.testing.assert_allclose(center(drawn), center(large), atol=1)


@pytest.mark.parametrize("radius", [6, 14, 25])
def test_the_center_is_matched_although_growing_or_shrinking_moves_it(radius):
    source, target = tailed(50, 30), ellipse(62.5, 71, radius, radius)
    drawn, resized, borrowed = (planar.redraw(*way) for way in (
        (source, target, "size_position"), (source, target, "size"), (target, source, "shape")))
    assert drawn.sum() == resized.sum() == borrowed.sum() == target.sum()
    assert np.abs(center(drawn) - center(target)).max() <= .5 and np.abs(center(borrowed) - center(target)).max() <= .5
    assert np.abs(center(resized) - center(source)).max() <= .5


@pytest.mark.parametrize("radius", [3, 9, 16, 30, 50])
def test_a_rescaled_mask_has_the_area_and_center_of_the_target(radius):
    source, target = ellipse(40, 60, 19, 12) & ~ellipse(38, 70, 8, 7), ellipse(60.5, 71, radius, radius * .8)
    drawn = planar.rescale(source, target)
    assert drawn.sum() == target.sum() and np.linalg.norm(center(drawn) - center(target)) < .5
    assert np.array_equal(planar.rescale(np.roll(source, (11, -9), axis=(0, 1)), target), drawn)


def test_rescaling_keeps_a_bite_that_moving_the_outline_fills():
    yy, xx = np.mgrid[:128, :145]
    bite = lambda y, x, scale: (np.abs(yy - y) <= 3.5 * scale) & (xx >= x) & ellipse(y, x, 18 * scale, 18 * scale)
    source, there = ellipse(60, 60, 18, 18) & ~bite(60, 60, 1), bite(63, 70, 2.4)
    target = ellipse(63, 70, 43.2, 43.2) & ~there
    scaled, grown = planar.rescale(source, target), planar.redraw(source, target, "size_position")
    assert scaled.sum() == grown.sum() == target.sum() and dice(scaled, target) >= .98
    assert scaled[there].mean() < .1 and grown[there].mean() > .8


def test_scores_of_one_image_match_masks_scored_one_by_one():
    masks = np.stack((ellipse(16, 30, 21, 17), ellipse(40, 38, 15, 20), np.zeros((128, 145), dtype=bool)))
    pairs = planar.ordered_pairs(len(masks))
    native, redrawn, agreement, areas, _ = planar.score_image(masks, masks, pairs)
    assert native[2, 2] == 1
    np.testing.assert_allclose(planar.dice_table(masks, masks), native)
    for k, method in enumerate(planar.METHODS):
        drawn = np.stack([planar.redraw(masks[a], masks[b], method) for a, b in pairs])
        assert areas[k].tolist() == drawn.sum(axis=(1, 2)).tolist()
        np.testing.assert_allclose(agreement[1 + k], [dice(mask, masks[b]) for mask, b in zip(drawn, pairs[:, 1])], atol=1e-7)
        np.testing.assert_allclose(redrawn[:, k], [[dice(p, mask) for mask in drawn] for p in masks], atol=1e-7)
        if method == "size_position":
            assert np.array_equal(planar.redraw_pairs(masks, pairs), drawn)


def test_random_draws_switch_exactly_as_many_pixels():
    source, target = ellipse(40, 50, 14, 16), ellipse(40, 50, 25, 27)              # one within the other
    n, m = source.sum(), target.sum()
    for switched in (0, 1, 300, m - n):
        got = planar.random_draws(np.stack([source, target]), source, target, switched, 7, np.random.default_rng(1))
        assert got[:, 0] == pytest.approx(np.full(7, 2 * n / (2 * n + switched)))
        assert got[:, 1] == pytest.approx(np.full(7, 2 * (n + switched) / (n + switched + m)))


def test_random_draws_average_to_the_random_correction():
    source, target = ellipse(40, 50, 25, 20), ellipse(48, 58, 21, 30)
    predictions = np.stack([ellipse(44, 52, 22, 24), ellipse(38, 60, 17, 31)])
    disputed = (source ^ target).sum()
    switched = int(disputed * .4)
    got = planar.random_draws(predictions, source, target, switched, 4000, np.random.default_rng(2))
    expected = planar.random_correction(planar.dice_table(predictions, np.stack((source, target)))[None], np.array([[float(disputed)]]),
                                        np.array([[float(disputed - switched)]]), np.array([[source.sum(), target.sum()]]),
                                        predictions.sum(axis=(1, 2))[None], np.array([[0, 1]]))
    assert got.mean(axis=0) == pytest.approx(expected[0, :, 0], abs=3e-4) and got.std(axis=0).min() > 1e-4


def test_elongation_is_the_log_ratio_of_the_axes_along_the_long_one():
    y, x = np.mgrid[:200, :200] - 99.5
    drawn = lambda ratio, turn: (y * np.cos(turn) + x * np.sin(turn))**2 / ratio + (x * np.cos(turn) - y * np.sin(turn))**2 * ratio < 50**2
    ratios, turns = np.array([1, 1.3, 1.3, 1.3, 2]), np.array([0, 0, np.pi / 2, np.pi / 8, .3])
    got = planar.elongation(np.stack([*(drawn(*way) for way in zip(ratios, turns)), np.zeros((200, 200), bool)]))
    assert got[:5] == pytest.approx(np.log(ratios)[:, None] * np.stack((np.cos(2 * turns), np.sin(2 * turns)), axis=-1), abs=.003)
    assert np.isnan(got[5]).all()
