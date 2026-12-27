"""Models that each learned from one rater: how closely they draw their teacher's size, and what a new rater gains by choosing another model."""
import numpy as np

from analysis import common, published


def size_correlation(spread):
    """Correlation between the log sizes of the models and of their teachers' outlines on the same images."""
    pairs = [(size, spread["rater_sizes"][model.split("/")[0]]) for model, size in spread["model_sizes"].items()]
    return float(np.corrcoef(np.log(pairs).T)[0, 1])


def switching(scores, raters):
    """Mean gain in points of a new rater who replaces the kept model by the best one under their own outlines.

    ``scores`` is {model: {rater: Dice}}, and ``raters`` holds the scores of the kept model for every new rater. The kept
    model leads under the majority vote of the other raters and did not learn from the new one. The best model is sought
    among all models of these raters, and among those that did not learn from the new rater either.
    """
    scores = {model: row for model, row in scores.items() if model.split("/")[0] in raters}
    gains = {"all_models_pp": [], "models_of_other_raters_pp": []}
    for rater, rows in raters.items():
        kept = np.mean([row["keep_pct"] for row in rows])
        gains["all_models_pp"].append(max(row[rater] for row in scores.values()) - kept)
        gains["models_of_other_raters_pp"].append(max(row[rater] for model, row in scores.items() if model.split("/")[0] != rater) - kept)
    return {name: float(np.mean(x)) for name, x in gains.items()}


def correlation_with_published(scores, structure):
    """How the mean scores of the models of every rater under every rater agree with those that others have published for RIGA."""
    raters = list(next(iter(scores.values())))
    table = [np.mean([list(row.values()) for model, row in scores.items() if model.split("/")[0] == rater], axis=0) for rater in raters]
    return {name: published.agreement(name, table) for name, (data, target, _) in published.TABLES.items() if (data, target) == ("RIGA", structure)}


def summarize(results=None):
    """Read from the summaries of the redrawn outlines and of the changed predictions, by default in results.json."""
    results = results or common.read_json(common.RESULTS)
    outlines, predictions = (results[part]["settings"]["riga_taught"] for part in ("reference_change", "model_change"))
    report = {}
    for structure in common.STRUCTURES:
        spread, changed = outlines[structure]["spread"], predictions[structure]
        scores, groups = changed["changed_predictions"]["all"]["as_drawn"]["scores_pct"], changed["resized_for_a_rater"]["groups"]
        report[structure] = {"correlation_of_model_and_teacher_sizes": {group: size_correlation(spread[group]) for group in ("all", "core")},
                             "correlation_with_published": correlation_with_published(scores, structure),
                             "switching": {group: switching(scores, groups[group]["raters"]) for group in ("all", "core")}}
    return {"taught_models": report}
