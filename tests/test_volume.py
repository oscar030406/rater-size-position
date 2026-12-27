import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt, gaussian_filter, label

from redraw import planar, volume


def blob(seed, shape, radius, rough=.6):
    """One irregular solid outline near the middle of the window."""
    rng = np.random.default_rng(seed)
    noise = gaussian_filter(rng.standard_normal(shape), 4)
    middle = np.array(shape) / 2 + rng.uniform(-3, 3, len(shape))
    away = np.sqrt(sum((axis - at)**2 for axis, at in zip(np.ogrid[tuple(slice(n) for n in shape)], middle)))
    parts, _ = label(away / radius + rough * noise / noise.std() / 3 < 1)
    return parts == np.bincount(parts.ravel())[1:].argmax() + 1


def ball(center, radius, shape=(48, 50, 52)):
    return sum((axis - at)**2 for axis, at in zip(np.ogrid[tuple(slice(n) for n in shape)], center)) <= radius**2


def paint(redrawn, shape):
    out = np.zeros(shape, dtype=bool)
    out.ravel()[redrawn[0]] = True
    return out


def redraw(change, source, target):
    return paint(change(volume.Outline(source), volume.Outline(target)), source.shape)


def grown(mask, factor):
    return paint(volume.changed(volume.Outline(mask), factor, 0), mask.shape)


def dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum())


@pytest.mark.parametrize("seed", range(6))
def test_outlines_in_images_are_redrawn_as_with_two_dimensions(seed):
    rng = np.random.default_rng(100 + seed)
    a, b = (blob(rng.integers(10**6), (150, 161), rng.uniform(9, 24)) for _ in range(2))
    assert np.array_equal(redraw(volume.matched, a, b), planar.redraw(a, b, "size_position"))
    assert np.array_equal(redraw(volume.rescaled, a, b), planar.rescale(a, b))


@pytest.mark.parametrize("factor", [.02, .5, .99, 1.01, 2.2, 6])
def test_volumes_are_exact_and_follow_the_distance_in_three_dimensions(factor):
    mask = blob(5, (60, 62, 64), 11)
    drawn = grown(mask, factor)
    distance = np.where(mask, -distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1, 1:-1], distance_transform_edt(~mask))
    assert drawn.sum() == round(mask.sum() * factor)
    assert distance[drawn].max() <= distance[~drawn].min()


@pytest.mark.parametrize("change", [volume.matched, volume.rescaled])
def test_a_redrawn_outline_has_the_volume_and_center_of_the_other(change):
    a, b = blob(1, (60, 62, 64), 12, rough=1.2), blob(51, (60, 62, 64), 7, rough=1.2)
    for source, target in ((a, b), (b, a)):
        drawn = redraw(change, source, target)
        assert drawn.sum() == target.sum()
        assert np.abs(volume.Outline(drawn).center - volume.Outline(target).center).max() <= .5 + 1e-9


def test_notches_scale_with_the_outline_but_fill_up_as_it_grows():
    block = np.zeros((80, 80, 80), dtype=bool)
    block[30:50, 30:50, 30:50] = True
    block[37:43, 30:44, 30:50] = False                              # a slot of 6 voxels, open to one side
    twice = np.zeros_like(block)
    twice[20:60, 20:60, 20:60] = np.kron(block[30:50, 30:50, 30:50], np.ones((2, 2, 2), dtype=bool))
    target = np.roll(twice, (1, -2, 3), axis=(0, 1, 2))
    assert dice(redraw(volume.rescaled, block, target), target) > .98
    assert dice(redraw(volume.matched, block, target), target) < .9
    assert np.array_equal(redraw(volume.rescaled, block, block), block)


@pytest.mark.parametrize("change", [volume.matched, volume.rescaled])
def test_an_outline_goes_on_beyond_the_window(change):
    """What lies outside counts towards the volume, and the part inside is that of a larger window."""
    small, target = np.zeros((2, 30, 30, 30), dtype=bool)
    small[2:12, 10:20, 12:24] = True
    target[1:15, 4:24, 5:28] = True
    where, count = change(volume.Outline(small), volume.Outline(target))
    everywhere = redraw(change, np.pad(small, 30), np.pad(target, 30))
    assert count == target.sum() == everywhere.sum() > len(where)
    assert np.array_equal(paint((where, count), small.shape), everywhere[30:60, 30:60, 30:60])


def test_dice_at_volumes_matches_the_redrawn_masks():
    mask, others = blob(3, (50, 50, 50), 10), np.stack([blob(4, (50, 50, 50), 8), blob(6, (50, 50, 50), 12)])
    factors = np.array([.3, 1, 1.7])
    expected = [[dice(grown(mask, factor), other) for factor in factors] for other in others]
    assert np.allclose(volume.dice_at_volumes(volume.Outline(mask), others.reshape(2, -1), factors), expected)


def test_typical_change_by_hand():
    volumes = np.array([[10, 20], [30, 90], [4000, 4000], [0, 40]])
    centers = np.array([[[1, 1, 1], [2, 4, 1]], [[5, 5, 5], [6, 7, 5]], [[5, 5, 5], [90, 5, 5]], [[np.nan] * 3, [9, 9, 9]]], dtype=float)
    factors, steps = volume.typical_change(volumes, centers, planar.ordered_pairs(2))
    assert factors == pytest.approx([2, .5])                                        # neither the largest nor the empty outline decides
    assert steps.tolist() == [[1, 2, 0], [-1, -2, 0]]


def test_a_ball_is_its_own_ball_and_a_cube_is_not():
    assert volume.ball_dice(ball((22, 25.4, 24), 12)) > .99
    cube, square = np.zeros((60, 60, 60), dtype=bool), np.zeros((200, 200), dtype=bool)
    cube[10:50, 10:50, 10:50] = True
    square[40:140, 60:160] = True
    # A ball of volume 1 reaches .1204 beyond every side of the unit cube, a circle of area 1 .0642 beyond those of the unit square.
    assert volume.ball_dice(cube) == pytest.approx(.8415, abs=.004) and volume.ball_dice(square) == pytest.approx(.9094, abs=.002)
    slab = np.zeros((6, 40, 40), dtype=bool)
    slab[1:5, 8:32, 8:32] = True
    assert volume.ball_dice(slab, beyond=True) == pytest.approx(volume.ball_dice(np.pad(slab, 20)), abs=1e-3)


def test_empty_outlines_stay_empty():
    empty, filled = np.zeros((20, 20, 20), dtype=bool), ball((9, 10, 11), 5, (20, 20, 20))
    for change in (volume.matched, volume.rescaled):
        for source, target in ((empty, filled), (filled, empty), (empty, empty)):
            assert not redraw(change, source, target).any()
    assert not grown(empty, 2).any()
    assert volume.dice_at_volumes(volume.Outline(empty), filled.reshape(1, -1), np.ones(3)).tolist() == [[0, 0, 0]]
