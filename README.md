**English** | [简体中文](README.zh-CN.md)

# Why segmentation models trade places when the rater changes

Code and results of: Zexin Lin. Size and Position, More Than Shape: Why Segmentation Models of Compact Targets Trade Places
When the Rater Changes. 2026.

Segmentation models are ranked by their Dice score against outlines that a person, the rater, has drawn. With another
rater's outlines, the same predictions can rank differently. We turned one rater's outlines into another's in two steps,
first size and position, then shape, and scored the same predictions after each step.

- **Size and position matter most.** On the optic disc and cup, 97% of 806 reversals of two models had already happened after
  the first step. If that step holds back random pixels in place of the shape, it is 81%.
- **A simple law.** The Dice lost to a wrong size grows with the square of the mismatch, with nothing fitted. In our data this
  holds up to a size ratio of about 1.5.
- **What to do with it.** Benchmarks can also report the Dice at matched size and position, and the relative size of each model.
  For a new rater of the optic cup, resizing a model with five outlined images gained 0.6 to 4.7 points on average, mostly for
  the raters who draw unusually large or small.
- **Limits.** Resizing did not help on pancreatic tumors, whose size ratio varies from patient to patient. On white-matter
  lesions, many and small, volume explained little on two of three scanners.

![Change of every gap in step 1, in step 2 and through random pixels, for optic disc and cup, skin lesions and pancreatic tumors](figure.png)

*How the gap between two models changes from one rater to another. On the diagonal, one step brings the whole change. Gray:
random pixels in place of shape, just as many.*

## Try it without data

```bash
pip install -r requirements.txt
python -m pytest
```

Python 3.10 or later. This gives the outline of one rater the size and position of another:

```python
import numpy as np
from redraw.planar import redraw

y, x = np.mgrid[:256, :256]
ellipse = lambda cy, cx, a, b: ((y - cy) / a)**2 + ((x - cx) / b)**2 < 1
dice = lambda a, b: 2 * (a & b).sum() / (a.sum() + b.sum())

first, second = ellipse(128, 128, 50, 44), ellipse(132, 126, 64, 70)  # two raters
small, large = ellipse(128, 128, 48, 46), ellipse(130, 127, 66, 66)   # two models
midway = redraw(first, second, "size_position")
for name, outline in (("first", first), ("size and position of the second", midway), ("second", second)):
    print(f"{name}: {dice(small, outline):.3f} {dice(large, outline):.3f}")
```

The larger model takes the lead as soon as the size and position change.

## Your own models

```bash
python rater_size.py report --models models --reference rater
python rater_size.py resize --masks models/unet --factor 1.2 --out unet_resized
```

`models/` holds one folder of masks per model, and `rater/` the masks of the rater under the same file names. About five
images are enough to find a factor. Masks can be PNG, TIFF, BMP or NPY files, or NIfTI files in 2-D and 3-D.

| Column of the report | Meaning |
|---|---|
| `dice` | Mean Dice with the rater |
| `matched_dice` | The same after every mask took the area and center of the rater's |
| `relative_size` | Total area of the model divided by that of the rater |
| `empty_pct` | Percent of empty masks. They count 0 in both scores |
| `factor`, `dice_resized` | Area factor with the highest mean Dice on these images, and that Dice |
| `expected_gain` | Points of Dice that the law expects from resizing on new images. From five images this is rough and often too high |

Resize the masks of a model by its factor. If the expected gain is below one point, resizing is hardly worth it.

## Contents

| Path | Content |
|---|---|
| `rater_size.py` | The program above. Needs no other file |
| `redraw/` | Redrawing masks in 2-D and 3-D, and the law |
| `train/` | Data preparation and training |
| `analysis/` | Scores, statistics, tables and figures of the paper |
| `results.json` | All results behind the tables, the figures and the text |
| `data/README.md` | Where to download each data set |

## Reproduce the paper

**Tables and Figures 3 to 6, in seconds.** They only need `results.json`. Figures 1 and 2 show outlines and also need the data
and the trained models.

```bash
python -m analysis tables
python -m analysis figures
```

**Statistics, in about an hour.** Unpack the archives `scores-01.zip` to `scores-20.zip` from
[release v1.0](https://github.com/oscar030406/rater-size-position/releases/tag/v1.0) here (3.4 GB, CC BY 4.0).
`python -m analysis summarize` then computes all of `results.json`. It takes 8 GB of memory.

**Everything, in several days on one GPU.** Download the data as [data/README.md](data/README.md) describes, then:

```bash
for data in refuge chaksu riga skin white_matter tumors organs; do python -m train $data; done
python -m analysis score
python -m analysis summarize predictions     # tells which model every new rater keeps
python -m train finetune
python -m analysis summarize
python -m analysis figures
```

On a laptop with a GeForce RTX 5070, training took 5 to 15 hours per data set and up to 3 GB of GPU memory. Preparing the
tumors needs 18 GB of main memory. The scans of CURVAS (organs) need a conversion that is not part of this code; their scores
are in `scores-01.zip`. Models that are trained again differ slightly from ours, and so do all numbers.

## Citation and license

Please cite the paper ([CITATION.cff](CITATION.cff)). The code is under the [MIT license](LICENSE). The data sets keep their
own licenses. The preprint, the code and `results.json` are at <https://doi.org/10.5281/zenodo.25604484>.
