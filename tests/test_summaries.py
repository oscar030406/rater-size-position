"""Small summaries of the scores, checked by hand."""
import math

import numpy as np
import pytest

from analysis import few_images, predictions, references, sizes, tumors, white_matter
from redraw import planar

EVERYONE = {"all": (np.ones(1, dtype=bool), None)}


def test_relative_size_is_the_mean_over_training_runs_and_an_empty_run_counts_as_zero():
    """Two of three runs draw the area of the reference and the third draws nothing, so that the model draws two thirds of it."""
    data = {"prediction_areas": np.array([[100, 100, 0], [900, 900, 0]]), "common_areas": np.array([100, 900]), "names": np.array(["a"]),
            "run_models": np.zeros(3, dtype=int), "common_dice": np.ones((2, 3)), "common_matched": np.ones((2, 3))}
    for module in (predictions, white_matter):
        assert module.matched_scores(data, EVERYONE)["all"]["models"]["a"]["size_relative_to_reference"] == pytest.approx(2 / 3)


def test_the_gap_of_an_example_on_the_way_from_one_rater_to_another():
    """Two runs of model x and one of model y, on two images. The redrawn scores of the pair (R1, R2) come after step 1 from R1 to R2."""
    native = np.array([[[.8, .5], [.6, .5], [.5, .6]], [[.8, .5], [.8, .5], [.6, .7]]])         # image, run, rater
    redrawn = np.zeros((2, 3, len(planar.METHODS), 2))
    redrawn[:, :, planar.METHODS.index("size_position")] = [[[.52, .7], [.5, .7], [.61, .5]], [[.5, .7], [.5, .7], [.7, .6]]]
    data = {"raters": np.array(["R1", "R2"]), "pairs": np.array([(0, 1), (1, 0)]), "native": native, "redrawn": redrawn,
            "models": np.array(["x", "x", "y"])}
    gaps = references.example_gaps(data, ("R1", "R2"), ("x", "y"))
    np.testing.assert_allclose(gaps, [[20, 20, -10, -10], [20, 10, -20, -20]], atol=1e-9)
    np.testing.assert_allclose(references.example_gaps(data, ("R2", "R1"), ("y", "x")), -gaps[:, ::-1], atol=1e-9)


def test_first_places_count_only_between_the_total_areas_of_the_smallest_and_the_largest_rater():
    """R1 draws 1.2 times as large as the vote and R2 0.9 times. Levels are measured from where each outline starts, whatever its own scale is."""
    change = lambda start, factor, larger: {"x": start + math.log(factor), "new_winner_larger": larger}
    starts = {"consensus": {"x": 7., "changes": [change(7., .85, "too small"), change(7., 1.15, "vote"), change(7., 1.25, "too large")]},
              "R1": {"x": 7.5, "changes": [change(7.5, .8, "R1 at 0.96"), change(7.5, 1.05, "R1 at 1.26")]},
              "R2": {"x": 6.5, "changes": [change(6.5, 1.3, "R2 at 1.17"), change(6.5, .95, "R2 at 0.86")]}}
    results = {"winner_by_size": {"settings": {"refuge": {"cup": {"groups": {"all": {"starts": starts}}}}}},
               "reference_change": {"settings": {"refuge": {"cup": {"spread": {"all": {"rater_sizes": {"R1": 1.2, "R2": .9}}}}}}}}
    assert sizes.changes_in_range(results, "refuge", "cup", "all") == ["vote", "R1 at 0.96", "R2 at 1.17"]


def test_the_control_on_tumors_switches_as_many_voxels_as_the_first_step_settles():
    """A step that ends at the second rater settles every disputed voxel, and a step that changes nothing settles none."""
    rng = np.random.default_rng(3)
    outlined, predicted = (rng.random((n, 4, 6, 5)) < .4 for n in (2, 3))
    dice = lambda rater: [2 * (output & rater).sum() / (output.sum() + rater.sum()) for output in predicted]
    for step, end in ((1, 1), (0, 0)):
        reached = np.flatnonzero(outlined[step]), np.count_nonzero(outlined[step])
        scores = tumors.score_draws(predicted, outlined, [reached], [(0, 1)], rng)
        np.testing.assert_allclose(scores[..., 0], np.tile(dice(outlined[end]), (len(scores), 1)), rtol=1e-6)


def test_a_lower_score_tells_which_case_ends_worse():
    worse = np.array([True, False, False, True])
    assert few_images.chance_to_tell(np.array([1., 2., 3., 0.]), worse) == 1
    assert few_images.chance_to_tell(np.array([3., 1., 2., 4.]), worse) == 0
    # The first case is below one of the two others and level with one, and the last is above both.
    assert few_images.chance_to_tell(np.array([1., 1., 2., 5.]), worse) == pytest.approx(1.5 / 4)
    assert few_images.chance_to_tell(np.arange(4.), np.zeros(4, dtype=bool)) is None


def test_quality_of_a_forecast():
    found = few_images.forecast(np.array([1., 2., 3., 4.]), np.array([-1., 2., 1., 4.]), np.array([.3, .1, .2, .4]))
    assert found["rms_error_pp"] == pytest.approx(math.sqrt(2))
    assert found["chance_to_tell_worse"] == {"law": 1, "mismatch_alone": pytest.approx(1 / 3)}


def test_the_product_of_two_spreads_needs_a_coefficient_to_have_a_scale():
    """The law gives every change exactly. The product ranks them just as well but is off by the factor, 1 or 4, around its geometric mean 2."""
    rows = [{"model_spread": m, "rater_spread": r, "expected_rms_pp": f * m * r, "actual_rms_pp": f * m * r}
            for m, r, f in ((1, 1, 1), (2, 1, 4), (3, 3, 1), (4, 4, 4))]
    found = sizes.rank_correlations(rows)
    assert found["rank_correlation_with_actual"]["product_of_spreads"] == found["rank_correlation_with_actual"]["expected_rms_pp"] == pytest.approx(1)
    off = found["typical_factor_between_actual_and_expected"]
    assert off["law"] == pytest.approx(1) and off["product_of_spreads_with_one_fitted_coefficient"] == pytest.approx(2)
