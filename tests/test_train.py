"""The parts of the training code in which an error would go unnoticed."""
import numpy as np
import torch

from train import eyes, loop, organs, tumors, white_matter
from train.networks import ENCODERS, NETWORKS


def test_every_network_returns_logits_of_the_input_size():
    for arch, network in NETWORKS.items():
        model = network(2, pretrained=False).eval()
        assert model(torch.zeros(1, 3, 64, 64)).shape == (1, 2, 64, 64), arch
        inside = [name.startswith(ENCODERS[arch]) for name, _ in model.named_parameters()]
        assert any(inside) and not all(inside), arch        # fine-tuning can freeze the encoder and nothing else


def test_image_and_mask_flip_and_turn_together():
    mask = np.random.default_rng(0).random((1, 1, 16, 16)) > .5
    data = loop.Augmented((255 * mask.repeat(3, axis=1)).astype(np.uint8), mask, "unet_scratch")
    for _ in range(20):
        image, target = data[0]
        assert torch.equal(image[:1], target)


def test_a_batch_loss_ignores_which_slice_the_target_is_in():
    """Taken slice by slice, the Dice loss would reward an empty output on slices without a target."""
    logits, targets = torch.full((2, 1, 8, 8), -30.), torch.zeros(2, 1, 8, 8)
    targets[0, 0, :4] = 1
    spread = torch.cat((targets[:, :, :2], targets[:, :, 2:4].flip(0), targets[:, :, 4:]), dim=2)
    assert torch.isclose(loop.mixed_loss_of_batch(logits, targets), loop.mixed_loss_of_batch(logits, spread))
    assert loop.mixed_loss_of_batch(logits, targets) > loop.mixed_loss(logits, targets) + .1


def test_learning_rates_warm_up_and_decay():
    for arch, first in (("unet_scratch", 1e-3 / 5), ("nnunet_2d", 1e-2)):
        optimizer, schedule = loop.warmup_and_decay(arch, NETWORKS[arch](1), epochs=20)
        rates = []
        for _ in range(20):
            rates.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            schedule.step()
        assert np.isclose(rates[0], first) and rates[-1] < .15 * max(rates)


def test_disc_square_stays_inside_the_image():
    disc = np.zeros((100, 200), dtype=bool)
    disc[:10, 190:] = True
    assert eyes.disc_square(disc) == (slice(0, 35), slice(165, 200))


def test_likeliest_voxels_keep_ties_and_leave_out_the_impossible():
    places, logits = loop.likeliest_voxels(np.array([[1., 3.], [2., 2.], [-np.inf, 0.]], dtype=np.float32), 2)
    assert places.tolist() == [1, 2, 3] and logits.tolist() == [3, 2, 2]
    assert loop.likeliest_voxels(np.array([-np.inf, 1.]), 9)[0].tolist() == [1]


def test_slices_return_to_their_own_grid():
    slices = np.random.default_rng(0).random((2, 132, 240))
    square = white_matter.pad_to_square(slices)
    assert square.shape == (2, 256, 256)
    assert np.array_equal(white_matter.cut_to((132, 240), square), slices)


def test_a_cut_cube_has_voxels_of_1_mm_with_the_feet_first():
    x, y, z = np.meshgrid(np.arange(40), np.arange(50), np.arange(30), indexing="ij")
    center, spacing = np.array([20., 25., 15.]), np.array([.5, .5, 2.])
    for axis, volume in enumerate((x, y, z)):
        cube = tumors.cut(volume, center, spacing, -1, 8)
        along = np.moveaxis(cube, 2 - axis, 0)[:, 4, 4]
        assert np.allclose(along, center[axis] + (np.arange(8) - 3.5) / spacing[axis])
    assert (tumors.cut(np.ones((4, 4, 4)), np.full(3, 1.5), np.ones(3), 0, 8)[:2] == 0).all()


def test_equal_logits_at_the_edge_count_in_part():
    logits, drawn = np.array([2., 1., 1., 0.]), np.array([True, True, False, False])
    assert organs.dice_at_volume(logits, drawn) == .75
