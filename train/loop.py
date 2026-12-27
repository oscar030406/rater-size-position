"""Training and prediction, shared by all data sets."""
import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from analysis import common
from redraw import levels
from train.networks import ENCODERS, NETWORKS

CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if CUDA else "cpu")
BFLOAT16 = torch.bfloat16 if CUDA and torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
BATCH_SIZE = 16
if CUDA:
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


# ---------- inputs ----------

def normalize(images, arch):
    """Scale images with intensities from 0 to 1, of shape (..., channel, height, width), as the network expects them."""
    if arch == "unet_scratch":
        return images
    if arch == "nnunet_2d":
        mean, std = images.mean(dim=(-2, -1), keepdim=True), images.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    else:       # the statistics of ImageNet
        mean, std = (torch.tensor(x, device=images.device).view(3, 1, 1) for x in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    return (images - mean) / std


class Augmented(Dataset):
    """Images (image, channel, height, width) as bytes with their masks (image, structure, height, width), flipped and turned at random."""

    def __init__(self, images, masks, arch):
        self.images, self.masks, self.arch = images, masks, arch

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        pair = [torch.from_numpy(self.images[i]).float().div_(255), torch.from_numpy(self.masks[i]).float()]
        for axis in (2, 1):
            if random.random() < 0.5:
                pair = [torch.flip(x, dims=[axis]) for x in pair]
        turns = random.randint(0, 3)
        image, mask = (torch.rot90(x, turns, dims=[1, 2]) for x in pair)
        return normalize(image, self.arch), mask


# ---------- losses ----------

cross_entropy = F.binary_cross_entropy_with_logits


def mixed_loss(logits, targets):
    """The mean of the cross-entropy and of a Dice loss that is taken image by image."""
    p = torch.sigmoid(logits)
    dice = (2 * (p * targets).sum(dim=(2, 3)) + 1e-6) / (p.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + 1e-6)
    return 0.5 * cross_entropy(logits, targets) + 0.5 * (1 - dice).mean()


def mixed_loss_of_batch(logits, targets):
    """The same with one Dice for all slices of a batch together.

    Many slices of a scan hold no target. A Dice loss taken slice by slice rewards a model for predicting nothing there,
    and a model can settle on predicting nothing anywhere.
    """
    return mixed_loss(*(x.reshape(1, 1, -1, x.shape[-1]) for x in (logits, targets)))


def loss_at_all_scales(outputs, targets, loss):
    """The loss of a network with one output, or with several, in which every coarser one has half the weight of the one before."""
    if not isinstance(outputs, list):
        return loss(outputs, targets)
    weights = [0.5**i for i in range(len(outputs))]
    return sum(w / sum(weights) * loss(out, F.interpolate(targets, size=out.shape[-2:])) for w, out in zip(weights, outputs))


# ---------- training ----------

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_optimizer(arch, model):
    """SGD as in nnU-Net for its network, and else AdamW, with a higher rate for some decoders, which start from random weights."""
    if arch == "nnunet_2d":
        return torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.99, nesterov=True, weight_decay=3e-5)
    encoder_rate, decoder_rate, decay = {"segformer_b0": (1e-4, 1e-3, 1e-2), "unet_r34": (3e-4, 1e-3, 1e-2),
                                         "unet_scratch": (1e-3, 1e-3, 1e-4)}.get(arch, (3e-4, 3e-4, 1e-2))
    groups = {encoder_rate: [], decoder_rate: []}
    for name, parameter in model.named_parameters():
        groups[encoder_rate if name.startswith(ENCODERS[arch]) else decoder_rate].append(parameter)
    return torch.optim.AdamW([{"params": params, "lr": rate} for rate, params in groups.items()], weight_decay=decay, fused=CUDA)


def warmup_and_decay(arch, model, epochs, warmup=5):
    """The optimizer and its schedule: polynomial decay as in nnU-Net for its network, and else a cosine after a warm-up."""
    def factor(epoch):
        if arch == "nnunet_2d":
            return (1 - epoch / epochs) ** 0.9
        if epoch < warmup:
            return (epoch + 1) / warmup
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1, (epoch - warmup) / max(epochs - warmup, 1))))

    optimizer = make_optimizer(arch, model)
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def autocast(half):
    return torch.amp.autocast("cuda", dtype=half, enabled=CUDA and half != torch.float32)


def make_scaler(half):
    return torch.amp.GradScaler("cuda", enabled=CUDA and half == torch.float16)


def update(model, images, masks, optimizer, scaler, half, loss):
    """One step of training. Returns the loss."""
    optimizer.zero_grad(set_to_none=True)
    with autocast(half):
        value = loss_at_all_scales(model(images.to(DEVICE, non_blocking=True)), masks.to(DEVICE, non_blocking=True), loss)
    scaler.scale(value).backward()
    scaler.step(optimizer)
    scaler.update()
    return value.item()


def fit(arch, seed, images, masks, *, epochs=None, updates=None, last_epoch=None, batch_size=BATCH_SIZE, half=BFLOAT16,
        loss=mixed_loss, optimization=warmup_and_decay):
    """Train one network on images (image, channel, height, width) as bytes and masks (image, structure, height, width).

    The length is given in epochs or in updates of the weights. ``last_epoch`` stops earlier on the same schedule.
    ``half`` is the half precision used on a GPU.
    """
    start = time.perf_counter()
    seed_everything(seed)
    loader = DataLoader(Augmented(images, masks, arch), batch_size=batch_size, shuffle=True, drop_last=True, pin_memory=CUDA,
                        generator=torch.Generator().manual_seed(seed))
    epochs = epochs or math.ceil(updates / len(loader))
    updates = updates or epochs * len(loader)
    model = NETWORKS[arch](masks.shape[1]).to(DEVICE).train()
    optimizer, schedule = optimization(arch, model, epochs)
    scaler, done = make_scaler(half), 0
    for _ in range(last_epoch or epochs):
        losses = []
        for x, y in loader:
            losses.append(update(model, x, y, optimizer, scaler, half, loss))
            done += 1
            if done == updates:
                break
        schedule.step()
        if not math.isfinite(sum(losses)):
            raise FloatingPointError(f"the loss of {arch}, seed {seed}, is not finite")
    print(f"trained {arch}, seed {seed}, in {(time.perf_counter() - start) / 60:.1f} min, loss {np.mean(losses):.4f}", flush=True)
    return model


@torch.inference_mode()
def predict(model, arch, images, *, batch_size=BATCH_SIZE, half=BFLOAT16):
    """Logits (image, structure, height, width) in single precision."""
    model.eval()
    logits = []
    for i in range(0, len(images), batch_size):
        x = normalize(torch.from_numpy(images[i:i + batch_size]).to(DEVICE, dtype=torch.float32).div_(255), arch)
        with autocast(half):
            logits.append(model(x).float().cpu().numpy())
    return np.concatenate(logits)


# ---------- files ----------

def run_path(setting, model, seed):
    """Where the outputs of one trained model are. ``model`` is the architecture, after the rater who taught it if there is one."""
    return common.ROOT / "runs" / setting / f"{model.replace('/', '__')}__s{seed}.npz"


def missing_runs(setting, models, seeds):
    return [(model, seed) for model in models for seed in seeds if not run_path(setting, model, seed).exists()]


def save_logits(setting, model, seed, logits):
    common.save_npz(run_path(setting, model, seed), logits=logits.astype(np.float16))


def likeliest_voxels(logits, count):
    """The ``count`` voxels with the highest logits, and all others that equal the lowest of them, as flat places with their logits."""
    values = logits.ravel()
    count = min(count, np.isfinite(values).sum())
    if not count:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    places = np.flatnonzero(values >= np.partition(values, -count)[-count])
    return places.astype(np.int32), values[places]


def save_voxels(setting, model, seed, scans):
    """Save the likeliest voxels of every scan. ``scans`` yields the name of a scan, its logits, and the least volume to cover.

    The logits of all voxels would take 3 GB per model. The voxels saved suffice to enlarge the output to the largest size that
    the analysis looks at. The output itself holds the voxels with logits from zero up.
    """
    arrays = {}
    for name, logits, least in scans:
        volume = np.count_nonzero(logits >= 0)
        count = max(int(np.rint(volume * np.exp(levels.GRID[-1]))), least) if volume else 0
        arrays[f"{name}__voxels"], arrays[f"{name}__logits"] = likeliest_voxels(logits, count)
    common.save_npz(run_path(setting, model, seed), **arrays)


def weights_path(setting, arch, seed):
    return common.ROOT / "runs/weights" / setting / f"{arch}__s{seed}.pt"


def save_weights(setting, arch, seed, model):
    path = weights_path(setting, arch, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_weights(setting, arch, seed):
    return torch.load(weights_path(setting, arch, seed), map_location="cpu", weights_only=True)


def load_model(setting, arch, seed):
    model = NETWORKS[arch](2, pretrained=False)
    model.load_state_dict(load_weights(setting, arch, seed))
    return model.to(DEVICE)
