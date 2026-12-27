# Data

All data are public. Put the downloads into `data/raw/`, or into another folder named in the environment variable
`DATASETS_DIR`.

| Data | Source | License | Files |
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

The data sets keep their own licenses.
