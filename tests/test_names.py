"""Every name that one module of the analysis takes from another exists there."""
import ast
import importlib
import inspect
from pathlib import Path

import pytest

import analysis

FILES = sorted(p.stem for p in Path(analysis.__file__).parent.glob("[!_]*.py"))


@pytest.mark.parametrize("name", FILES)
def test_names_of_other_modules_exist(name):
    module = importlib.import_module(f"analysis.{name}")
    others = {alias: x for alias, x in vars(module).items() if inspect.ismodule(x) and x.__name__.startswith(("analysis.", "redraw."))}
    used = {(node.value.id, node.attr) for node in ast.walk(ast.parse(Path(module.__file__).read_text(encoding="utf-8")))
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in others}
    assert not [f"{alias}.{attr}" for alias, attr in used if not hasattr(others[alias], attr)]
