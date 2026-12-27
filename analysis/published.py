"""Predict published cross-rater score tables from how large the raters draw.

In these tables every model learned from one rater and was scored against every rater. No score is used for the prediction
except the mean of the table. The sizes come from the public masks of the two data sets.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image

from analysis import common
from redraw.levels import coefficient
from redraw.planar import interaction_rms

SIZES = common.ROOT / "analysis/published_sizes.json"
SIDE = 256
# The published models learned from two of the three sources of RIGA and were scored on the third.
RIGA_SETS = {"train": ("BinRushed", "MESSIDOR_Base1", "MESSIDOR_Base2", "MESSIDOR_Base3"), "test": ("Magrabia",)}

# Rows are the models that learned from rater 1 to n, columns the raters they are scored against, in percent.
TABLES = {
    # Ji et al. 2021, Tables 1 (Dice) and 2 (soft Dice)
    "ji2021_cup_dice": ("RIGA", "cup", [
        [85.2, 82.3, 81.5, 83.2, 79.5, 75.5], [83.4, 83.6, 78.5, 82.3, 78.4, 76.4], [82.9, 80.0, 83.3, 78.6, 81.3, 76.5],
        [79.8, 80.9, 77.0, 87.5, 72.5, 69.1], [80.3, 77.5, 79.0, 73.1, 81.7, 77.4], [79.0, 76.4, 76.3, 70.4, 79.9, 80.3]]),
    "ji2021_cup_soft": ("RIGA", "cup", [
        [78.96, 76.68, 77.52, 75.75, 77.83, 74.13], [78.82, 80.65, 77.12, 77.42, 78.00, 73.80], [77.02, 77.31, 82.49, 76.14, 76.40, 74.85],
        [76.47, 80.42, 76.69, 86.88, 72.31, 68.95], [78.37, 76.73, 78.13, 72.67, 80.53, 74.44], [77.72, 75.35, 75.10, 69.90, 78.31, 78.60]]),
    "ji2021_disc_soft": ("RIGA", "disc", [
        [95.11, 93.88, 95.24, 95.15, 95.60, 95.55], [95.74, 95.48, 95.38, 95.12, 95.01, 95.27], [95.30, 94.63, 96.21, 94.73, 94.14, 95.09],
        [95.20, 94.38, 94.81, 96.58, 95.52, 95.39], [95.18, 94.82, 95.05, 95.18, 95.34, 95.97], [95.05, 94.64, 95.39, 95.16, 95.09, 96.34]]),
    # Liao et al. 2024, Table I (soft Dice)
    "liao2023_cup_soft": ("RIGA", "cup", [
        [84.29, 80.79, 79.82, 78.91, 80.49, 76.57], [84.71, 84.20, 79.87, 81.16, 80.91, 77.93], [82.76, 79.69, 83.10, 78.39, 81.47, 76.73],
        [81.46, 82.16, 78.53, 87.90, 74.47, 70.57], [82.93, 79.99, 81.62, 75.94, 83.15, 77.64], [80.94, 78.48, 78.14, 73.62, 81.64, 80.45]]),
    "liao2023_disc_soft": ("RIGA", "disc", [
        [96.16, 95.08, 95.57, 96.29, 95.91, 96.47], [95.72, 95.50, 95.52, 96.13, 96.13, 96.27], [95.10, 94.50, 96.53, 96.20, 96.28, 95.92],
        [95.92, 95.30, 96.18, 96.79, 96.84, 96.43], [95.27, 94.83, 96.27, 96.39, 96.69, 95.91], [95.92, 95.31, 96.23, 96.56, 96.45, 96.90]]),
    # Wu et al. 2024, Table 2 (Dice). The authors sorted the four outlines of every slice by area, so rater 1 is always the smallest.
    "wu2024_nodule_dice": ("LIDC", "nodule", [
        [87.80, 87.47, 85.49, 80.67], [87.16, 89.08, 88.59, 85.15], [85.29, 88.48, 89.40, 87.20], [80.80, 85.48, 88.22, 88.90]]),
}


def riga_areas(path):
    """Total disc and cup area of the six raters on the training and the test images."""
    def read(name):
        with ZipFile(path) as archive:
            grays = []
            for r in range(1, 7):
                with archive.open(f"{name}-{r}.tif") as file, Image.open(file) as image:
                    grays.append(np.asarray(image.convert("L").resize((SIDE, SIDE), Image.Resampling.NEAREST)))
        gray = np.stack(grays)
        return np.stack(((gray > 0).sum(axis=(1, 2)), ((gray >= 64) & (gray <= 192)).sum(axis=(1, 2))))

    result = {}
    for part, sources in RIGA_SETS.items():
        with ZipFile(path) as archive:
            names = {row["mask"].removesuffix(".tif") for source in sources for split in ("train", "test")
                     for row in csv.DictReader(io.StringIO(archive.read(f"{source}_{split}.csv").decode("utf-8-sig")))}
        with ThreadPoolExecutor(common.WORKERS) as pool:
            disc, cup = sum(pool.map(read, names)).tolist()
        result[part] = {"images": len(names), "disc": disc, "cup": cup}
    return result


def lidc_areas(folder):
    """Total area of the smallest to the largest outline, on slices where all four radiologists drew."""
    import nibabel as nib

    nodules = {}
    with open(folder / "annotations.csv", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            nodules.setdefault((row["case_id"], row["nodule_id"]), []).append(folder / row["mask_path"])
    nodules = [paths for paths in nodules.values() if len(paths) == 4 and all(path.exists() for path in paths)]

    def read(paths):
        areas = np.stack([(np.asarray(nib.load(path).dataobj) > 0).sum(axis=(0, 1)) for path in paths], axis=1)
        return np.sort(areas[(areas > 0).all(axis=1)], axis=1)

    with ThreadPoolExecutor(common.WORKERS) as pool:
        areas = np.concatenate(list(pool.map(read, nodules)))
    return {"nodules": len(nodules), "slices": len(areas), "nodule": areas.sum(axis=0).tolist()}


def measure_raters():
    """Measure how large the raters of the two public data sets draw. The result comes with the code."""
    sizes = {"RIGA": riga_areas(common.DATASETS / "riga-masks/RIGAPlus.zip"), "LIDC": lidc_areas(common.DATASETS / "lidc-idri")}
    SIZES.write_text(json.dumps(sizes, indent=1) + "\n", encoding="utf-8", newline="\n")


def centered(table):
    return table - table.mean(axis=0) - table.mean(axis=1, keepdims=True) + table.mean()


def compare(scores, model_areas, rater_areas):
    """The interaction of models and raters in a score table, and the one expected from the sizes that they draw."""
    table = np.asarray(scores, dtype=float)
    n, k = table.shape
    # From the RMS of the interaction to the RMS over all pairs of models and of raters.
    to_pairs = 2 * np.sqrt(n / (n - 1) * k / (k - 1))
    x, r = (np.log(areas) - np.log(areas).mean() for areas in (model_areas, rater_areas))
    observed, expected = centered(table), coefficient(table.mean() / 100) * np.outer(x, r)
    # What is known if only the order of the sizes is given.
    ranks = np.outer(*(np.argsort(np.argsort(v)) - (len(v) - 1) / 2 for v in (x, r)))
    correlation = lambda other: float(np.corrcoef(observed.ravel(), other.ravel())[0, 1])
    return {"mean_score_pct": float(table.mean()), "rater_sizes": np.exp(r).tolist(),
            "actual_rms_pp": float(to_pairs * interaction_rms(table)), "expected_rms_pp": float(to_pairs * interaction_rms(expected)),
            "correlation": correlation(expected), "order_only_correlation": correlation(ranks),
            "own_teacher_correlation": correlation(centered(np.eye(n, k))), "actual_pp": observed.tolist(), "expected_pp": expected.tolist()}


def agreement(name, scores):
    """Correlation of a published table with other scores by the same raters, once the means of models and raters are removed from both."""
    return float(np.corrcoef(*(centered(np.asarray(table, dtype=float)).ravel() for table in (TABLES[name][2], scores)))[0, 1])


def summarize():
    sizes, found = common.read_json(SIZES), {}
    for name, (data, structure, scores) in TABLES.items():
        # For the nodules, one set of sizes stands for both the models and the raters.
        areas = [sizes["RIGA"][part][structure] for part in ("train", "test")] if data == "RIGA" else [sizes["LIDC"]["nodule"]] * 2
        found[name] = compare(scores, *areas)
    return {"published_tables": {"tables": found, "correlation_of_the_disc_tables": agreement("ji2021_disc_soft", TABLES["liao2023_disc_soft"][2])}}


if __name__ == "__main__":
    measure_raters()
