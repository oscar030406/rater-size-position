import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt

from redraw import lesions

SPACING = (1.2, 0.977)
SHAPE = (9, 48, 60)


def ball(z, y, x, rz, r):
    zz, yy, xx = np.ogrid[:SHAPE[0], :SHAPE[1], :SHAPE[2]]
    return ((zz - z) / rz)**2 + ((yy - y) / r)**2 + ((xx - x) / r)**2 <= 1


def box_of(mask):
    return [(int(axis.min()), int(axis.max())) for axis in np.nonzero(mask)]


def paint(voxels, shape=SHAPE):
    out = np.zeros(shape, dtype=bool)
    out.ravel()[voxels] = True
    return out


def dice(a, b):
    total = a.sum() + b.sum()
    return 2 * (a & b).sum() / total if total else 1


@pytest.fixture
def raters():
    """One lesion drawn by both raters, one only by A and one only by B."""
    parts = {"shared_a": ball(4, 14, 15, 2.2, 5), "shared_b": ball(4, 16, 17, 3.2, 7),
             "only_a": ball(2, 36, 12, 1.2, 3), "only_b": ball(6, 34, 45, 1.2, 4)}
    parts["only_b"][6, 34, 49:51] = True
    return parts, parts["shared_a"] | parts["only_a"], parts["shared_b"] | parts["only_b"]


def test_distance_is_in_plane_and_in_millimeters(raters):
    signed = lesions.boundary_distance(raters[1], SPACING)
    for plane, found in zip(raters[1], signed):
        if plane.any():
            expected = np.where(plane, -distance_transform_edt(plane, SPACING), distance_transform_edt(~plane, SPACING))
            np.testing.assert_allclose(found, expected, atol=1e-6)
        else:
            assert np.isposinf(found).all()


def test_growth_is_exact_nested_and_uses_one_distance_threshold(raters):
    mask = raters[1]
    distance = lesions.boundary_distance(mask, SPACING).ravel()
    order = lesions.growth_order(mask, SPACING, 6 * mask.sum())
    assert len(order) == len(set(order)) == 6 * mask.sum()
    assert np.array_equal(np.sort(order[:mask.sum()]), np.flatnonzero(mask))
    for volume in (1, 50, mask.sum() + 37, 4 * mask.sum()):
        np.testing.assert_array_equal(lesions.growth_order(mask, SPACING, volume), order[:volume])
        # No voxel left out is closer than one that was taken.
        left = np.setdiff1d(np.arange(mask.size), order[:volume])
        assert distance[left].min() >= distance[order[:volume]].max()


def test_growth_stays_in_drawn_slices_and_on_the_canvas():
    mask = np.zeros((3, 6, 7), dtype=bool)
    mask[1, 0, 0] = True
    np.testing.assert_array_equal(np.sort(lesions.growth_order(mask, SPACING, 1000)), np.arange(42, 84))


def test_a_lesion_grows_in_the_same_way_alone_and_in_the_whole_volume(raters):
    mask = raters[0]["shared_a"]
    box = tuple(slice(low, high + 1) for low, high in box_of(mask))
    for volume in (60, 1500):
        np.testing.assert_array_equal(lesions.growth_order(mask[box], SPACING, volume, [s.start for s in box], SHAPE),
                                      lesions.growth_order(mask, SPACING, volume))


def test_redraws_have_known_volume_position_and_presence(raters):
    parts, a, b = raters
    near = np.zeros(SHAPE, dtype=bool)
    near[:, :28, :30] = True
    volume_a, volume_b = parts["shared_a"].sum(), parts["shared_b"].sum()
    center = {name: np.argwhere(mask).mean(axis=0) for name, mask in parts.items()}
    drawn = {method: paint(voxels) for method, voxels in lesions.redraws(a, b, SPACING)[0].items()}
    assert tuple(drawn) == lesions.METHODS and drawn["size"].sum() == b.sum()
    expected = {"lesion_size": (volume_b, "shared_a"), "lesion_size_position": (volume_b, "shared_b"),
                "lesion_all": (volume_b, "shared_b"), "presence": (volume_a, "shared_a")}
    for method, (volume, at) in expected.items():
        shared, others = drawn[method] & near, drawn[method] & ~near
        assert shared.sum() == volume
        assert np.abs(np.argwhere(shared).mean(axis=0) - center[at]).max() <= 0.5 + 1e-9
        if method in ("lesion_all", "presence"):
            assert others.sum() == parts["only_b"].sum()
            assert box_of(others) == box_of(parts["only_b"])
        else:
            np.testing.assert_array_equal(others, parts["only_a"])
    np.testing.assert_array_equal(drawn["presence"] & near, parts["shared_a"])


def test_empty_masks(raters):
    a, empty = raters[1], np.zeros(SHAPE, dtype=bool)
    left = {method: len(voxels) for method, voxels in lesions.redraws(a, empty, SPACING)[0].items()}
    assert left == {"size": 0, "lesion_size": a.sum(), "lesion_size_position": a.sum(), "lesion_all": 0, "presence": 0}
    new = {method: len(voxels) for method, voxels in lesions.redraws(empty, a, SPACING)[0].items()}
    assert new == {"size": 0, "lesion_size": 0, "lesion_size_position": 0, "lesion_all": a.sum(), "presence": a.sum()}


@pytest.mark.parametrize("dims", [(1, 1, 1), (1, 2, 2), (3, 4, 1), (2, 5, 6), (5, 9, 8)])
def test_an_ellipsoid_has_the_requested_volume_and_box(dims):
    for volume in range(1 if dims == (1, 1, 1) else 2, np.prod(dims) + 1):
        mask = lesions.ellipsoid(dims, volume)
        assert mask.sum() == volume and box_of(mask) == [(0, n - 1) for n in dims]


def test_scores_of_a_resized_output_match_the_masks(raters):
    _, a, b = raters
    references, factors = np.stack((a, b)).reshape(2, -1), np.array([.4, 1, 2.5])
    curves, at_volumes = lesions.score_resized(a, references, SPACING, factors, [b.sum()])
    grown = [paint(lesions.growth_order(a, SPACING, round(a.sum() * factor))) for factor in factors]
    assert np.allclose(curves, [[dice(mask, reference) for mask in grown] for reference in (a, b)])
    same_volume = paint(lesions.growth_order(a, SPACING, b.sum()))
    assert np.allclose(at_volumes[:, 0], [dice(same_volume, a), dice(same_volume, b)])
    nothing = lesions.score_resized(np.zeros(SHAPE, dtype=bool), references, SPACING, factors, [5])
    assert not any(scores.any() for scores in nothing)
