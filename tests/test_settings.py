"""Which data every analysis covers when it is asked to score all of them."""
import inspect

import pytest

from analysis import __main__ as program, common


@pytest.mark.parametrize("name", ["sizes", "cup_to_disc"])
def test_analyses_of_the_cup_and_disc_skip_the_skin(name, monkeypatch):
    """Skin lesions have one structure, so an analysis that reads two of them must not get the skin."""
    module, seen = program.importlib.import_module(f"analysis.{name}"), []
    assert inspect.signature(module.score).parameters
    # Like the original, the stand-in takes a setting.
    monkeypatch.setattr(module, "score", lambda setting: seen.append(setting))
    program.score(module, None)
    assert seen == list(common.EYES)
