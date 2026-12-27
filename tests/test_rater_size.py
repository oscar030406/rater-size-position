import numpy as np
from PIL import Image
import pytest

import rater_size
from redraw import planar


def disk(radius, at=(48, 48), side=96, squeeze=1.):
    y, x = np.ogrid[:side, :side]
    return ((y - at[0]) * squeeze)**2 + ((x - at[1]) / squeeze)**2 <= radius**2


def save(folder, masks, value=255):
    folder.mkdir(parents=True)
    for k, mask in enumerate(masks):
        Image.fromarray((mask * value).astype(np.uint8)).save(folder / f"case{k}.png")


def test_a_model_that_draws_small_gets_the_factor_of_the_rater(tmp_path):
    save(tmp_path / "rater", [disk(20), disk(24)])
    save(tmp_path / "models/small", [disk(16), disk(19)])
    save(tmp_path / "models/exact", [disk(20), disk(24)])
    exact, small = rater_size.report(tmp_path / "models", tmp_path / "rater")
    assert exact[0] == "exact" and exact[2] == exact[3] == 100 and exact[6] == 1 and exact[8] == 0
    assert small[6] == pytest.approx((20 / 16)**2, rel=.06)
    assert small[3] > 98 and small[7] > 98 > small[2]
    assert small[4] == pytest.approx((16**2 + 19**2) / (20**2 + 24**2), rel=.01)


def test_the_expected_gain_follows_the_law(tmp_path):
    save(tmp_path / "rater", [disk(20)] * 3)
    save(tmp_path / "models/a", [disk(18, at) for at in ((46, 48), (48, 51), (50, 47))])
    row, = rater_size.report(tmp_path / "models", tmp_path / "rater")
    log_ratio = np.log(disk(20).sum() / disk(18).sum())
    assert row[8] == pytest.approx(100 * log_ratio**2 / (4 * np.pi * (1 - row[2] / 100)))


def test_empty_masks_count_zero_in_both_scores(tmp_path):
    save(tmp_path / "rater", [disk(20), disk(20)])
    save(tmp_path / "models/a", [disk(20), np.zeros((96, 96), bool)])
    row, = rater_size.report(tmp_path / "models", tmp_path / "rater")
    assert row[2] == row[3] == row[5] == 50 and row[4] == .5


def test_masks_change_as_in_the_paper():
    a, b = disk(20, squeeze=1.2) | disk(9, at=(40, 66)), disk(15, at=(52, 41))
    mine, paper = rater_size.matched(a, b, (1., 1.)), planar.redraw(a, b, "size_position")
    assert mine.sum() == paper.sum() == b.sum()
    # Only pixels at equal distance from the outline can differ.
    assert (mine ^ paper).sum() <= .02 * b.sum()


def test_resizing_keeps_the_area_exact_and_grows_by_distance_in_millimeters():
    mask = np.zeros((40, 40, 12), bool)
    mask[15:25, 15:25, 5:7] = True
    new = rater_size.resized(mask, (1., 1., 5.), 3 * mask.sum())
    assert new.sum() == 3 * mask.sum() and new[mask].all()
    assert not new[..., :5].any() and not new[..., 7:].any()


def test_resized_files_keep_type_and_values(tmp_path):
    save(tmp_path / "old", [disk(10)], value=7)
    rater_size.main(["resize", "--masks", str(tmp_path / "old"), "--factor", "2", "--out", str(tmp_path / "new")])
    new = np.asarray(Image.open(tmp_path / "new/case0.png"))
    assert new.dtype == np.uint8 and set(np.unique(new)) == {0, 7}
    assert (new > 0).sum() == 2 * disk(10).sum()


def test_nifti_keeps_its_voxel_size(tmp_path):
    nibabel = pytest.importorskip("nibabel")
    volume = np.repeat(disk(10)[..., None], 4, axis=2).astype(np.int16)
    (tmp_path / "old").mkdir()
    nibabel.save(nibabel.Nifti1Image(volume, np.diag([.5, .5, 3, 1])), tmp_path / "old/a.nii.gz")
    rater_size.resize(tmp_path / "old", 1.5, tmp_path / "new")
    image = nibabel.load(tmp_path / "new/a.nii.gz")
    assert image.header.get_zooms() == (.5, .5, 3) and np.asarray(image.dataobj).sum() == round(1.5 * volume.sum())


def test_a_missing_prediction_is_named(tmp_path):
    save(tmp_path / "rater", [disk(20), disk(20)])
    save(tmp_path / "models/a", [disk(20)])
    with pytest.raises(SystemExit, match="case1"):
        rater_size.report(tmp_path / "models", tmp_path / "rater")
