"""Prepare a data set and train all its models, with the settings of the paper. Models that are finished are skipped.

The downloads are expected in data/raw, or in the folder named in the environment variable DATASETS_DIR.
"""
import argparse
import importlib

from train.networks import NETWORKS

DATA = {"refuge": "retinal photographs, seven raters",
        "chaksu": "retinal photographs, five raters. Also exchanges models with REFUGE, so train refuge first",
        "riga": "retinal photographs, six raters. Also trains one group of models for each rater",
        "skin": "skin lesions, three annotation tools",
        "white_matter": "white-matter lesions in brain MRI, three raters and three scanners",
        "tumors": "pancreatic tumors in CT, one group of models for each of four radiologists",
        "organs": "three abdominal organs in CT, three radiologists",
        "finetune": "adapt models to a new rater with five images. Needs the models of refuge and chaksu, and the results of the analysis"}


def main():
    parser = argparse.ArgumentParser(prog="python -m train", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="data sets:\n" + "\n".join(f"  {name:13} {what}" for name, what in DATA.items()))
    parser.add_argument("data", choices=DATA, metavar="data", help="one of those below")
    parser.add_argument("--archs", nargs="+", choices=NETWORKS, help="only these architectures")
    parser.add_argument("--seeds", nargs="+", type=int, help="only these training seeds")
    args = parser.parse_args()
    module = importlib.import_module(f"train.{args.data}")
    module.prepare()
    module.train([arch for arch in module.ARCHITECTURES if arch in (args.archs or NETWORKS)],
                 [seed for seed in module.SEEDS if seed in (args.seeds or module.SEEDS)])


if __name__ == "__main__":
    main()
