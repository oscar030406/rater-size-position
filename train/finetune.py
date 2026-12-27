"""Fine-tune the model that each new rater would find in use on five images that this rater outlined, and score the cups.

Which model that is comes from the results of the analysis of predictions. The outputs are scored on the way, because
keeping them would take much space.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch.utils.data import DataLoader

from analysis import common, fine_tuning
from analysis.fine_tuning import DRAWS, FIXED, MEASURES, RECIPES
from train import eyes, loop
from train.networks import ENCODERS, NETWORKS

ARCHITECTURES, SEEDS = eyes.ARCHITECTURES, fine_tuning.SEEDS
HALF = torch.float16
CUP = common.STRUCTURES.index("cup")
# The setting in which the models were trained.
SOURCES = {"refuge": "refuge", "chaksu_to_refuge": "chaksu", "refuge_to_chaksu": "refuge", "chaksu": "chaksu"}
# What multiplies the learning rates of the original training, and whether the encoder stays as it is.
SETTINGS_OF_RECIPES = {"all_lr0.1": (0.1, False), "all_lr1": (1, False), "decoder_lr0.1": (0.1, True), "decoder_lr1": (1, True),
                       "all_lr0.1_batchnorm": (0.1, False)}


def fine_tune(arch, weights, images, masks, recipe, steps, seed):
    """Continue the original training with constant rates on a few images, which form one batch. Yields the model after each number of steps."""
    rate, decoder_only = SETTINGS_OF_RECIPES[recipe]
    model = NETWORKS[arch](masks.shape[1], pretrained=False).to(loop.DEVICE)
    loop.seed_everything(seed)
    model.load_state_dict(weights)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not (decoder_only and name.startswith(ENCODERS[arch])))
    optimizer, scaler = loop.make_optimizer(arch, model), loop.make_scaler(HALF)
    for group in optimizer.param_groups:
        group["lr"] *= rate
    loader = DataLoader(loop.Augmented(images, masks, arch), batch_size=len(images), shuffle=True, generator=torch.Generator().manual_seed(seed))
    done = 0
    for step in steps:
        model.train()
        if recipe != "all_lr0.1_batchnorm":
            # Five images give poor estimates of the activation statistics, so the model keeps the stored ones.
            for module in model.modules():
                if isinstance(module, torch.nn.BatchNorm2d):
                    module.eval()
        while done < step:
            for x, y in loader:
                scale = scaler.get_scale()
                if not np.isfinite(loop.update(model, x, y, optimizer, scaler, HALF, loop.mixed_loss)):
                    raise FloatingPointError(f"the loss of {arch} is not finite")
                # An overflow lowers the scale and leaves the weights alone, so it is not a step.
                done += scaler.get_scale() >= scale
        yield model


def kept_models(setting):
    """The model that every rater would find in use: the best one under another rater."""
    block = common.read_json(common.RESULTS)["model_change"]["settings"][setting]["cup"]["resized_for_a_rater"]
    return {rater: rows[0]["kept_model"] for rater, rows in block["groups"]["all"]["raters"].items()}


def prepare():
    """The images are those of the trained models."""


def train(archs, seeds):
    with ProcessPoolExecutor(common.WORKERS) as pool:
        for setting, source in SOURCES.items():
            with np.load(common.ROOT / "data" / f"{common.EYES[setting]}_outlines.npz") as z:
                raters, masks = z["raters"].tolist(), common.unpack(z["masks"])
            images = eyes.load_images(common.EYES[setting])
            kept = {rater: arch for rater, arch in kept_models(setting).items() if arch in archs}
            draws, folder = fine_tuning.drawn_images(len(images)), fine_tuning.score_folder(setting)
            for arch in sorted(set(kept.values())):
                for seed in seeds:
                    weights = loop.load_weights(source, arch, seed)
                    path = folder / f"before__{arch}__s{seed}.npz"
                    if not path.exists():
                        with np.load(loop.run_path(setting, arch, seed)) as z:
                            before = z["logits"][:, CUP] >= 0
                        common.save_npz(path, raters=raters, **pool.submit(fine_tuning.score_outputs, before, masks[:, :, CUP]).result())
                    for r, rater in enumerate(raters):
                        if kept.get(rater) != arch:
                            continue
                        for draw, recipe in [(d, name) for d in range(DRAWS) for name in (RECIPES if d == 0 else FIXED[:1])]:
                            path = folder / f"{rater}__{arch}__s{seed}__d{draw}__{recipe}.npz"
                            if path.exists():
                                continue
                            steps, chosen = RECIPES[recipe] if draw == 0 else FIXED[1:], draws[draw]
                            outputs = [loop.predict(model, arch, images, half=HALF)[:, CUP] >= 0 for model in
                                       fine_tune(arch, weights, images[chosen], masks[chosen, r], recipe, steps, 1000 * draw + seed)]
                            scores = list(pool.map(fine_tuning.score_outputs, outputs, [masks[:, r:r + 1, CUP]] * len(steps)))
                            common.save_npz(path, steps=steps, **{name: np.stack([one[name][:, 0] for one in scores]) for name in MEASURES})
                            print(f"fine-tuned {setting} {path.stem}", flush=True)
