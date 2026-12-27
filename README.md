# Size and Position, More Than Shape: Why Segmentation Models of Compact Targets Trade Places When the Rater Changes

Code of the paper by Zexin Lin, Nanjing University of Posts and Telecommunications.

Segmentation models are ranked by their Dice score against outlines that a person, the rater, has drawn. With
another rater's outlines, the same predictions can rank differently. We turned one rater's outlines into another's
in two steps, first size and position, then shape, and scored the same predictions after each step. On the optic
disc and cup in retinal photographs, nearly every reversal of two models had already happened after the first step.

| Path | Content |
|---|---|
| `rater_size.py` | Measures and resizes the masks of your own models. Needs no other file |
| `redraw/` | The methods: redrawing masks in 2-D and 3-D, and the law of how Dice changes with size |
| `analysis/` | Everything the paper computes from predictions, its tables and its figures |
| `train/` | Data preparation and training |
| `results.json` | All results behind the tables, the figures and the text |

## Install

```bash
pip install -r requirements.txt
python -m pytest
```

Python 3.10 or later. We used Python 3.13, PyTorch 2.11, NumPy 2.4 and SciPy 1.17 on Windows 11.

## Your own models

```bash
python rater_size.py report --models models --reference rater
python rater_size.py resize --masks models/unet --factor 1.2 --out unet_resized
```

`models/` holds one folder of masks per model, and `rater/` the masks of the rater under the same file names. About five
images are enough to find a factor. Masks can be PNG, TIFF, BMP or NPY files, or NIfTI files in 2-D and 3-D. The report has
one row per model:

| Column | Meaning |
|---|---|
| `dice` | Mean Dice with the rater |
| `matched_dice` | The same after every mask took the area and center of the rater's. It shows how well the model outlines, apart from size and position |
| `relative_size` | Total area of the model divided by that of the rater |
| `empty_pct` | Percent of empty masks. They count 0 in both scores |
| `factor` | Area factor with the highest mean Dice on these images |
| `dice_resized` | Mean Dice with this factor on the same images |
| `expected_gain` | Points of Dice that the law of the paper expects from resizing on new images |

To suit a model to a new rater, resize its masks by its factor. If the expected gain is below one point, leave the masks as
they are. One factor helps only where one size ratio describes most images. On many small lesions, or on targets such as
the pancreatic tumors in the paper, whose size ratio varies from patient to patient, it does not.

## Tables and figures

```bash
python -m analysis tables
python -m analysis figures
```

The first command needs only `results.json`. It writes the rows of each table in LaTeX, with the columns of the paper. The
figures also need the scores of single images, and Figures 1 and 3 the predictions and outlines. A figure whose data are
missing is left out.

## From scores to results

The scores of single images are with [release v1.0](https://github.com/oscar030406/rater-size-position/releases/tag/v1.0),
3.4 GB under CC BY 4.0. Unpack `scores-1.zip` and `scores-2.zip` here, then:

```bash
python -m analysis summarize                 # everything, into results.json
python -m analysis summarize references      # or one analysis
```

All of them together take about an hour and 8 GB of memory.

## From the public data to scores

Put the downloads into `data/raw/`, or into another folder named in the environment variable `DATASETS_DIR`.

| Data | Source | License | Files in `data/raw/` |
|---|---|---|---|
| REFUGE, seven raters | [REFUGE-MultiRater](https://huggingface.co/datasets/realslimman/REFUGE-MultiRater), revision f0222b4 | Apache-2.0 on that page. The REFUGE2 paper gives CC BY-NC-ND for the images | `refuge-multirater/REFUGE-Multirater.zip` |
| Chákṣu | [Figshare, version 2](https://doi.org/10.6084/m9.figshare.20123135.v2) | CC BY 4.0 | `chaksu/Train.zip`, `chaksu/Test.zip` |
| RIGA+ | [Zenodo 6325549](https://doi.org/10.5281/zenodo.6325549) | CC BY 4.0 | `riga-masks/RIGAPlus.zip` |
| ISIC 2018, task 1 | [ISIC challenge data](https://challenge.isic-archive.com/data/#2018) | CC0 | `isic2018/`: the training and test images and the training masks, zipped |
| IMA++, several outlines of ISIC images | [Zenodo 14201692](https://doi.org/10.5281/zenodo.14201692) | CC BY-NC-ND 4.0 | `ima-plusplus/`: `segs.zip`, `seg_metadata.csv`, `img_metadata.csv` |
| WMH 2017, brain MRI | [DataverseNL](https://doi.org/10.34894/AECRSD) | CC BY-NC 4.0 | `wmh2017/`: `training/`, `test/`, `additional_annotations/` |
| CURVAS-PDACVI, pancreatic tumors in CT | [Zenodo 17552201](https://doi.org/10.5281/zenodo.17552201) | CC BY 4.0. The scans are from [PANORAMA](https://doi.org/10.5281/zenodo.10599559), CC BY-NC 4.0 | `curvas-pdacvi/raw/`: the three archives |
| CURVAS, organs in abdominal CT | [Zenodo 13767408](https://doi.org/10.5281/zenodo.13767408) | CC BY 4.0 | `curvas/`, converted as `train/organs.py` describes |
| LIDC-IDRI, lung nodules | [LIDC-IDRI on Hugging Face](https://huggingface.co/datasets/MedOtter/LIDC-IDRI) | CC BY 3.0 | `lidc-idri/`: `annotations.csv` and `masks_annotation/`. Only `python -m analysis.published` reads it, to measure how large the raters of published studies draw |

```bash
python -m train refuge
python -m train chaksu                       # also applies its models to REFUGE and those of REFUGE to Chákṣu
python -m train riga
python -m train skin
python -m train white_matter
python -m train tumors
python -m train organs
python -m analysis score                     # all analyses, or: python -m analysis score references refuge
```

`python -m train <data>` prepares the data and trains all models of the paper with its settings. It saves their outputs in
`runs/`, and skips what is finished. The scans of CURVAS need a conversion that is not part of this code. The scores of its
organs are in `scores-2.zip`.

The fine-tuned models need the results of the other analyses, because each new rater keeps the model that led before:

```bash
python -m analysis summarize
python -m train finetune
python -m analysis summarize fine_tuning
```

On a laptop with an NVIDIA GeForce RTX 5070, training took between 5 hours (organs) and 15 hours (RIGA+ and tumors) per data
set and up to 3 GB of GPU memory. Preparing the tumors needs 18 GB of main memory. Models that are trained again differ
slightly from ours, and so do all numbers.

The code and `results.json` are archived at https://doi.org/10.5281/zenodo.25604484.

## License

MIT for the code. The data sets keep their own licenses.
