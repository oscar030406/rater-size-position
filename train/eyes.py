"""What the data sets of retinal photographs share: crops, files and training."""
import io

import numpy as np
from PIL import Image

from analysis import common
from train import loop

SIDE = 256
ARCHITECTURES = ("nnunet_2d", "deeplabv3_r50", "fpn_convnext", "unet_r34", "segformer_b0", "unet_scratch")
SEEDS = (0, 1, 2, 3, 4)


def read(data, mode):
    """An image file as an array, from its bytes."""
    with Image.open(io.BytesIO(data)) as image:
        return np.asarray(image.convert(mode))


def shrink(image):
    """Resize a (height, width, 3) image to 256 x 256 pixels, with the colors first."""
    return np.asarray(Image.fromarray(image).resize((SIDE, SIDE), Image.Resampling.BILINEAR)).transpose(2, 0, 1)


def shrink_mask(mask):
    return np.asarray(Image.fromarray(mask.astype(np.uint8)).resize((SIDE, SIDE), Image.Resampling.NEAREST)) > 0


def disc_square(disc):
    """Rows and columns of the square around the disc, with a side of 0.35 times the shorter side of the image."""
    side = round(0.35 * min(disc.shape))
    corner = [min(max(0, round(axis.mean()) - side // 2), n - side) for axis, n in zip(np.nonzero(disc), disc.shape)]
    return tuple(slice(start, start + side) for start in corner)


def save(name, images, masks):
    """Save images and the masks (image, rater, disc and cup, height, width) of all raters."""
    np.savez_compressed(common.ROOT / "data" / f"{name}_images.npz", images=np.stack(images))
    np.savez_compressed(common.ROOT / "data" / f"{name}_outlines.npz", raters=[f"R{i + 1}" for i in range(len(masks[0]))],
                        masks=np.packbits(np.stack(masks), axis=-1))


def prepared(*names):
    (common.ROOT / "data").mkdir(exist_ok=True)
    return all((common.ROOT / "data" / f"{name}_{kind}.npz").exists() for name in names for kind in ("images", "outlines"))


def load_images(name):
    with np.load(common.ROOT / "data" / f"{name}_images.npz") as z:
        return z["images"]


def load_masks(name, rater=None):
    """The masks (image, disc and cup, height, width) of one rater, or else the majority vote."""
    with np.load(common.ROOT / "data" / f"{name}_outlines.npz") as z:
        if rater:
            return common.unpack(z["masks"][:, z["raters"].tolist().index(rater)])
        return np.stack([common.majority(common.unpack(masks)) for masks in z["masks"]])


def apply_models(source, setting, images, archs, seeds, half):
    """Let the models trained in one setting outline the images of another."""
    for arch, seed in loop.missing_runs(setting, archs, seeds):
        loop.save_logits(setting, arch, seed, loop.predict(loop.load_model(source, arch, seed), arch, images, half=half))
        print(f"{setting}: {arch}, seed {seed}", flush=True)
