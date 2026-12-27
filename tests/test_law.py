import numpy as np
import pytest

from analysis import cup_to_disc, few_images, fine_tuning, law_checks
from redraw import law, planar
from redraw.levels import GRID, level_cutoffs, size_order


def circle(radius, y=40.0, x=40.0, size=80):
    yy, xx = np.mgrid[:size, :size]
    return (yy - y)**2 + (xx - x)**2 <= radius**2


def test_matched_dice_sees_shape_only():
    """A disc drawn at any size and place matches a disc, and a square does not."""
    square = np.zeros((80, 80), bool)
    square[25:49, 30:54] = True
    target = circle(14, 38, 42)
    assert law.dice(circle(10, 30, 30), target) < .5 and law.matched_dice(circle(10, 30, 30), target) > .96
    assert law.matched_dice(square, target) < .95
    assert law.matched_dice(np.zeros((80, 80), bool), target) == 0


def test_scaling_in_proportion_keeps_the_ratio_of_the_sides():
    """Moving the outline of the larger of two similar rectangles inwards by one distance makes it slimmer."""
    large, small = np.zeros((2, 80, 80), bool)
    large[20:60, 30:50] = True
    small[30:50, 35:45] = True
    assert law.matched_dice_in_proportion(large, small) > .99 and law.matched_dice(large, small) < .8


@pytest.mark.parametrize("step", [(0, 0), (3, -2), (-31, 0), (0, 45), (-90, 5)])
def test_dice_at_sizes_is_that_of_the_moved_and_resized_mask(step):
    mask, reference = circle(12, 38, 42) & ~circle(5, 30, 42), circle(15, 44, 35)
    curve = law.dice_at_sizes(*law.size_levels(mask), np.nonzero(reference), step)
    order = size_order(mask)
    for g in range(0, len(GRID), 8):
        rows, columns = (x + d for x, d in zip(np.nonzero(order <= level_cutoffs(order, mask.sum(), np.exp(GRID[g:g + 1]))[0][0]), step))
        inside = (rows >= 0) & (rows < 80) & (columns >= 0) & (columns < 80)
        moved = np.zeros((80, 80), bool)
        moved[rows[inside], columns[inside]] = True
        assert curve[g] == pytest.approx(law.dice(moved, reference))


def test_empty_masks_have_scores_but_no_center():
    levels, empty = law.size_levels(np.zeros((80, 80), bool)), np.zeros((80, 80), bool)
    assert not law.dice_at_sizes(*levels, np.nonzero(circle(9))).any() and (law.dice_at_sizes(*levels, np.nonzero(empty)) == 1).all()
    offsets = np.array([[2.4, -1.0], law.center(empty) - law.center(circle(9)), [3.4, -2.2]])
    assert law.common_step(offsets).tolist() == [3, -2] and law.common_step(offsets[1:2]).tolist() == [0, 0]


def test_logits_give_the_output_at_every_cut_and_size():
    rng = np.random.default_rng(6)
    logits, references = rng.normal(scale=6, size=(40, 40)).astype(np.float16), rng.random((3, 40, 40)) > .6
    logits[:2] = 0
    at_cuts = law.dice_at_cuts(logits, references)
    for c in (0, 30, law.AT_HALF, 80, 128):
        assert at_cuts[:, c] == pytest.approx([law.dice(logits >= law.CUTS[c], r) for r in references])
    # Without ties, the likeliest pixels are a definite set.
    logits = rng.permutation(1600).reshape(40, 40) - 1200.
    by_rank = law.dice_at_sizes_by_rank(logits.ravel(), logits.ravel() >= 0, references.reshape(3, -1), np.exp(GRID))
    for size in (0, 20, law.AS_DRAWN, 50):
        output = logits >= 400 - np.rint(400 * np.exp(GRID[size]))
        assert by_rank[:, size] == pytest.approx([law.dice(output, r) for r in references])


def test_every_run_takes_its_best_setting_on_the_outlined_images_and_is_scored_on_the_others():
    """Images can be drawn several times or not at all, and another quantity can be averaged at the setting that Dice chooses."""
    rng = np.random.default_rng(3)
    n, raters, runs, settings, start = 7, 2, 3, 9, 4
    curves, other = rng.random((2, n, raters, runs, settings)).astype(np.float32)
    curves[5] = 0                                              # nothing overlaps on this image, so it cannot choose
    order = np.stack([[5, 0, 1, 2], *(rng.permutation(n)[:4] for _ in range(3))])[None]
    cases = np.array([[1, 1, 1, 1, 1, 1, 1], [2, 0, 1, 1, 3, 1, 0]])
    for measured in (None, other):
        native, everyone, few, plain = law.fitted_scores(curves, start, np.arange(runs), cases, np.ones((2, runs)),
                                                         np.repeat(order, 2, axis=0), (1, 3, 4), measured)
        table = curves if measured is None else other
        at = lambda means, chosen: np.take_along_axis(means, chosen[..., None], axis=-1)[..., 0]
        for b, weights in enumerate(cases):
            average = np.average(table, axis=0, weights=weights)                           # rater, run, setting
            assert native[b].T == pytest.approx(average[..., start], abs=1e-6)
            assert everyone[b].T == pytest.approx(at(average, np.average(curves, axis=0, weights=weights).argmax(axis=-1)), abs=1e-6)
            for d in range(4):
                for s, size in enumerate((1, 3, 4)):
                    drawn = order[0, d, :size]
                    chosen = curves[drawn].mean(axis=0).argmax(axis=-1)
                    if drawn.tolist() == [5]:
                        chosen[:] = start
                    others = np.average(table, axis=0, weights=weights * ~np.isin(np.arange(n), drawn))
                    assert few[b, s, d].T == pytest.approx(at(others, chosen), abs=1e-6)
                    assert plain[b, s, d].T == pytest.approx(others[..., start], abs=1e-6)


def test_every_copy_of_an_outlined_image_stays_out_of_the_scores():
    """Only the outlined images like larger outputs. A replicate holds three copies of one of them and outlines two."""
    n, larger = 5, law.AS_DRAWN + 4
    curves = np.full((n, 1, 1, len(GRID)), .5)
    curves[:2, ..., larger], curves[2:, ..., larger] = 1, .3
    cases, order = np.array([[3, 1, 2, 0, 1]]), np.array([[[0, 0, 1]]])
    _, _, few, plain = law.fitted_scores(curves, law.AS_DRAWN, np.zeros(1, int), cases, np.ones((1, 1)), order, [2, 3])
    # With image 0 alone outlined, image 1 still counts once among four.
    assert few[0, :, 0, 0, 0] == pytest.approx([(1 + 3 * .3) / 4, .3]) and plain[0, :, 0, 0, 0] == pytest.approx([.5, .5])


def test_tables_of_models_and_raters_by_hand():
    # Raters 1 and 3 order the models alike and rater 2 reverses them.
    assert law.rank_agreement(np.array([[3., 1, 3], [2, 2, 2], [1, 3, 1.5]])) == pytest.approx(-1 / 3)
    table, pairs = np.random.default_rng(2).normal(size=(4, 3)), planar.ordered_pairs(3)
    changes = [(table[i, b] - table[j, b]) - (table[i, a] - table[j, a]) for i in range(4) for j in range(i + 1, 4) for a, b in pairs]
    assert law.gap_change(table) == pytest.approx(np.sqrt(np.mean(np.square(changes))))
    assert law.losses_between_raters(table) == pytest.approx([table[:, b].max() - table[table[:, a].argmax(), b] for a, b in pairs])
    # Scores under the second rater lie on a rising line over those under the first, so all gaps only stretch.
    assert law.stretch_share(np.stack((table[:, 0], 3 * table[:, 0] + 1), axis=-1)) == pytest.approx(100)


def test_left_after_swaps_by_hand():
    # The gap moves from -10 to 2. After the swaps it moves from -1 to .5, and from 2 to -1.
    left = law.left_after_swaps(np.array([[90., 80.], [84., 86.]]), np.array([[[81., 88.]], [[85.5, 85.]]]), planar.ordered_pairs(2))
    assert left == pytest.approx([100 * np.sqrt((1.5**2 + 3**2) / 2) / 12])


def test_the_law_tells_the_gains_from_one_size_and_from_one_shift():
    """Outlines that wobble around a circle, of another size or in another place, with no parameter fitted.

    Growing an outline smooths it and shrinking roughens it, so gains from both are averaged.
    """
    rng, (n, size, radius) = np.random.default_rng(12), (30, 140, 30)
    y, x = np.mgrid[:size, :size] - size / 2
    angle, distance = np.arctan2(y, x), np.hypot(y, x)
    waves = np.stack([f(k * angle) for k in range(3, 11) for f in (np.sin, np.cos)])
    shapes = 1 + .12 * np.tensordot(rng.normal(size=(n, len(waves))), waves, 1) / np.sqrt(len(waves) / 2)

    def gain(ratio, step):
        reference, curves, levels = np.nonzero(np.roll(distance < radius, step, axis=(0, 1))), {}, []
        levels = [law.size_levels(mask) for mask in distance < radius / np.sqrt(ratio) * shapes]
        for moved in ((0, 0), step):
            curves[moved] = np.mean([law.dice_at_sizes(*level, reference, moved) for level in levels], axis=0)
        native, best = curves[0, 0][law.AS_DRAWN], curves[step].max()
        mismatch = np.log(ratio)**2 + 2 * np.sum(np.square(step)) / law.squared_radius(len(reference[0]))
        return 100 * (best - native), law.expected_gain((best + native) / 2, mismatch)

    for cases in (((.75, (0, 0)), (1 / .75, (0, 0))), ((1, (3, -4)),)):
        actual, expected = np.mean([gain(*case) for case in cases], axis=0)
        assert actual > 1.5 and actual == pytest.approx(expected, rel=.35)


def test_the_kept_model_is_followed_to_the_new_rater():
    first = np.array([[[.9, .1], [.5, .6]]])                                          # model, reference
    native = np.array([[[.7, .3], [.8, .5]]])
    known = native + np.array([.1, .2])
    ways = {"resized": (native, known, known[:, None, None] - .05, native[:, None, None] - .02)}
    kept, keep, few, gain = few_images.follow_kept(ways, first, np.array([[0, 0], [1, 1], [0, 1]]))
    assert kept.tolist() == [[0, 1, 0]] and keep[0] == pytest.approx([.7, .5, .3])
    assert few["resized"][0, 0, 0] == pytest.approx([.75, .65, .45])
    assert gain["resized"]["all_images"] == pytest.approx([(.1 + .2 + .2) / 3])
    assert gain["resized"]["few"][0] == pytest.approx([(.07 + .17 + .17) / 3])        # against the kept model on the same images
    assert gain["best_model"]["all_images"] == pytest.approx([(.1 + 0 + .2) / 3])


def test_a_model_that_learned_from_the_new_rater_is_not_there_to_keep():
    data = {"setting": "riga_taught", "models": np.array(["R1/a", "R2/a"]), "raters": np.array(["R1", "R2"]), "votes": np.full((1, 2, 2), .8)}
    scores, _ = few_images.available_references(data)
    assert scores[0].tolist() == [[-1, .8], [.8, -1]]
    # Where every model learned from many raters, all of them may lead.
    assert (few_images.available_references({**data, "setting": "riga"})[0] == .8).all()


def test_the_total_area_names_the_wrong_model_where_one_large_image_outweighs_the_others():
    """Three images of concentric circles, two small targets and one large. Every image counts alike in the mean Dice."""
    common = np.array([1., 1., 4.])
    outputs, raters = np.array([[1., 1.1], [1., 1.1], [4.4, 4.]]), np.stack([common, 1.1 * common], axis=1)
    scores = 100 * (2 * np.minimum(outputs[:, :, None], raters[:, None]) / (outputs[:, :, None] + raters[:, None])).mean(axis=0)
    of_models, of_raters = law_checks.log_sizes(outputs, common), law_checks.log_sizes(raters, common)
    right = {measure: law_checks.moves(scores, of_models[measure], of_raters[measure])[1].tolist() for measure in of_models}
    assert right == {"total_area": [False], "median_ratio": [True]}


def test_one_factor_helps_the_usual_images_and_harms_those_with_the_opposite_mismatch():
    """Concentric circles. The rater draws f times as much as the first model, but 1/f times in one image of four, and as much as the second."""
    f = np.exp(.7)
    rater = np.array([[2.], [4.], [6.], [8.], [5.]])
    outputs = rater * [[1 / f, 1], [1 / f, 1], [1 / f, 1], [f, 1], [0, 1]]
    grown = outputs[:, None, :, None] * np.exp(GRID)
    resized = 2 * np.minimum(grown, rater[:, :, None, None]) / (grown + rater[:, :, None, None])
    found = law_checks.opposite_mismatch(outputs, rater, np.array([0, 1]), resized)
    assert (found["combinations"], found["opposite_pct"]) == (1, 25)
    # Growing by f takes three outputs to the outline and the fourth from f to f squared times the outline.
    assert found["gain_opposite_pp"] == pytest.approx(100 * (2 / (1 + f**2) - 2 / (1 + f)))
    assert found["gain_others_pp"] == pytest.approx(100 * (1 - 2 / (1 + f)))
    assert law_checks.far_from_the_usual_ratio(outputs, rater) == 12.5


def test_heights_of_resized_outputs_equal_those_of_the_masks():
    mask = circle(13, 30, 33) & ~circle(5, 18, 33)
    order = size_order(mask)
    cutoffs, _ = level_cutoffs(order, mask.sum(), np.exp(GRID))
    assert cup_to_disc.heights_at_every_size(mask).tolist() == [int(cup_to_disc.heights(order <= cut)) for cut in cutoffs]
    assert not cup_to_disc.heights(np.zeros((9, 9), dtype=bool)).any()


RADII = np.array([20, 24, 28, 32, 22, 30, 26, 34.])
OWN = np.array([1.2, .9, .85, 1.1, .8, 1.25, 1, .95])


@pytest.mark.parametrize("before, after, part", [
    ({"radii": RADII}, {"radii": RADII * np.exp(.35 / 2)}, "from_size"),
    ({"radii": RADII, "down": 6, "right": -3}, {"radii": RADII, "down": 1}, "from_shift"),
    ({"radii": RADII}, {"radii": RADII * OWN}, "from_every_image"),
    ({"radii": RADII, "stretch": 1.6}, {"radii": RADII}, "from_shape")])
def test_a_gain_is_credited_to_what_fine_tuning_changed(before, after, part):
    def discs(radii, down=0, right=0, stretch=1.0):
        """Discs around the middle of the image, moved by whole pixels, or ellipses of the same area."""
        yy, xx = np.mgrid[:128, :128] - 64.0
        return ((yy - down)**2 / stretch + (xx - right)**2 * stretch) <= radii[:, None, None]**2

    # The size steps of the grid reach the references of the first case exactly, so that perfect shapes can score 100.
    references = discs(RADII * {"from_size": np.exp(.5 / 2), "from_every_image": OWN}.get(part, 1))[:, None]
    old, new = ({name: x[:, 0] for name, x in fine_tuning.score_outputs(discs(**some), references).items()} for some in (before, after))
    found = fine_tuning.gains({name: x[None, None] for name, x in old.items()}, {name: x[None, None, None] for name, x in new.items()},
                              np.array([[1, 6]]), np.ones((1, len(RADII))))
    gain = {name: x.item() for name, x in found.items()}
    assert gain["fine_tuned"] > 4 and gain[part] == pytest.approx(gain["fine_tuned"], rel=.2)
    assert sum(gain[name] for name in ("from_size", "from_shift", "from_every_image", "from_shape")) == pytest.approx(gain["fine_tuned"])
