"""Small summaries of the scores, checked by hand."""
import numpy as np
import pytest

from analysis import predictions, white_matter

EVERYONE = {"all": (np.ones(1, dtype=bool), None)}


def test_relative_size_is_the_mean_over_training_runs_and_an_empty_run_counts_as_zero():
    """Two of three runs draw the area of the reference and the third draws nothing, so that the model draws two thirds of it."""
    data = {"prediction_areas": np.array([[100, 100, 0], [900, 900, 0]]), "common_areas": np.array([100, 900]), "names": np.array(["a"]),
            "run_models": np.zeros(3, dtype=int), "common_dice": np.ones((2, 3)), "common_matched": np.ones((2, 3))}
    for module in (predictions, white_matter):
        assert module.matched_scores(data, EVERYONE)["all"]["models"]["a"]["size_relative_to_reference"] == pytest.approx(2 / 3)
