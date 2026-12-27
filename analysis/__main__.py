"""Score the saved predictions, summarize the scores, and build the tables and figures of the paper.

python -m analysis score references refuge    score one analysis on one setting (default: all of both)
python -m analysis summarize references       write one analysis into results.json (default: all)
python -m analysis tables                     write the rows of the tables into tables/
python -m analysis figures                    draw the figures into figures/
"""
import argparse
import importlib
import inspect
import json

import numpy as np

from analysis import common

# In this order, because some analyses read the results of earlier ones.
MODULES = ("references", "metrics", "steps", "sizes", "outlines", "original_resolution", "simulated", "published", "predictions",
           "taught", "cup_to_disc", "organs", "fine_tuning", "white_matter", "tumors", "law_checks")


def plain(x):
    """Numbers and arrays as JSON takes them, with five decimals."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [plain(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    return round(x, 5) if isinstance(x, float) else x


def score(module, setting):
    """Score one analysis on one setting, or on all that it covers. Some analyses have no settings, and some only read others."""
    if not hasattr(module, "score"):
        return
    if not inspect.signature(module.score).parameters:
        print(module.__name__, flush=True)
        return module.score()
    for name in getattr(module, "SETTINGS", (*common.EYES, *common.SKIN)):
        if setting in (None, name):
            print(module.__name__, name, flush=True)
            module.score(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("score", "summarize", "tables", "figures"))
    parser.add_argument("analysis", nargs="?", choices=MODULES, metavar="analysis", help=", ".join(MODULES))
    parser.add_argument("setting", nargs="?", help=", ".join((*common.EYES, *common.SKIN)))
    args = parser.parse_args()
    if args.step in ("tables", "figures"):
        importlib.import_module(f"analysis.{args.step}").write(common.read_json(common.RESULTS), common.ROOT / args.step)
        return
    for name in [args.analysis] if args.analysis else MODULES:
        module = importlib.import_module(f"analysis.{name}")
        if args.step == "score":
            score(module, args.setting)
        else:
            print(name, flush=True)
            results = common.read_json(common.RESULTS) if common.RESULTS.exists() else {}
            results.update(plain(module.summarize()))
            common.RESULTS.write_text(json.dumps(results, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
