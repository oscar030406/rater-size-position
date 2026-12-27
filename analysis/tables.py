"""The tables of the paper and the supplement, as rows of LaTeX with the same columns as in the paper."""
import math
from itertools import combinations, permutations

from analysis import common, sizes

EYE_NAMES = {"refuge": "REFUGE, new camera", "refuge_source": "REFUGE, training camera", "chaksu_to_refuge": "Ch\\'ak\\d{s}u to REFUGE",
             "refuge_to_chaksu": "REFUGE to Ch\\'ak\\d{s}u", "chaksu": "Ch\\'ak\\d{s}u", "riga": "RIGA+", "riga_taught": "RIGA+, single-rater models"}
SKIN_PAIRS = {"skin_T2_T1": "Semi-automatic and polygon", "skin_T2_T3": "Semi-automatic and automatic", "skin_T1_T3": "Polygon and automatic"}
SKIN_NAMES = {pair: f"Skin, {name[0].lower()}{name[1:]}" for pair, name in SKIN_PAIRS.items()}
KINDS = {"cup": "Optic cup", "disc": "Optic disc", "lesion": "Skin lesions"}
# The groups of the table of the two steps: heading, target, and whether every model learned from one rater.
STEP_GROUPS = (("Main settings, optic cup", "cup", False), ("Main setting, optic disc", "disc", False),
               ("Single-rater models, optic cup", "cup", True), ("Skin lesions", "lesion", False))
MODEL_NAMES = {"fpn_convnext": "FPN-ConvNeXt", "deeplabv3_r50": "DeepLabV3", "segformer_b0": "SegFormer", "unet_r34": "U-Net, ResNet-34",
               "unet_scratch": "U-Net from scratch", "nnunet_2d": "nnU-Net style"}
TRAINING_IMAGES = {"refuge": 320, "refuge_source": 320, "refuge_to_chaksu": 320, "riga": 232, "riga_taught": 232, "chaksu": 1009,
                   "chaksu_to_refuge": 1009, **dict.fromkeys(SKIN_NAMES, 2075)}
SCANNERS = {"utrecht": "Philips, Utrecht", "singapore": "Siemens, Singapore", "ge3t": "GE, Amsterdam"}
ORGANS = {"pancreas": "CT, pancreas", "kidney": "CT, kidneys", "liver": "CT, liver"}
PUBLISHED = {"ji2021_cup_dice": "Optic cup, Dice (Ji et al. 2021)", "ji2021_cup_soft": "Optic cup, soft Dice (Ji et al. 2021)",
             "liao2023_cup_soft": "Optic cup, soft Dice (Liao et al. 2024)", "ji2021_disc_soft": "Optic disc, soft Dice (Ji et al. 2021)",
             "liao2023_disc_soft": "Optic disc, soft Dice (Liao et al. 2024)", "wu2024_nodule_dice": "Lung nodules, Dice (Wu et al. 2024)"}
METRICS = ("dice", "iou", "assd", "hd95", "nsd_1px", "nsd_2px", "nsd_3px")
TUMOR_TRAINING = 45                 # patients whose tumors the models learned from
MAIN = 1                            # least typical change of the main settings, in points
NONE = "--"


class Results:
    """The summary in results.json, with short ways to its parts."""

    def __init__(self, d):
        self.d = d
        self.model = d["model_change"]["settings"]

    def settings(self):
        """Yield (setting, structure, block on redrawn references), eyes first."""
        for structure in ("cup", "disc"):
            for s in common.EYES:
                yield s, structure, self.d["reference_change"]["settings"][s][structure]
        for s in common.SKIN:
            yield s, "lesion", self.d["skin_reference_change"]["pairs"][s[5:]]["batches"]["bce"]

    def on_models(self, s, structure, *path):
        """A block about redrawn predictions, or None where there is none."""
        x = self.model.get(s, {}).get(structure)
        for key in path:
            x = x.get(key) if isinstance(x, dict) else None
        return x


def number(value, digits=1):
    if value is None:
        return NONE
    text = f"{value:.{digits}f}"
    return text.replace("-", "$-$") if float(text) else text.lstrip("-")


def points(value):
    """Two digits below one point, one above."""
    return NONE if value is None else number(value, 2 if abs(value) < 1 else 1)


def ranged(value, interval, digits=0):
    if value is None:
        return NONE
    show = points if digits is None else lambda v: number(v, digits)
    return show(value) + (f" ({show(interval[0])} to {show(interval[1])})" if interval else "")


def left(share_pct):
    """Percent of the root-mean-square change that is left, from the share of squares explained."""
    return 100 * math.sqrt(max(1 - share_pct / 100, 0))


def pooled(bands):
    """Mean expected and actual gain and share of worse cases over several bands of expected gain, with every case counted alike."""
    cases = sum(b["cases"] for b in bands)
    return {"cases": cases, **{k: sum(b["cases"] * b[k] for b in bands if b["cases"]) / cases for k in ("expected_pp", "gain_pp", "worse_pct")}}


def reversed_orders(scores):
    """How often two models trade places between two raters, how often clearly, and in how many comparisons.

    ``scores`` holds the points of every model under every rater. Every pair of raters counts in both directions.
    """
    turned = clear = compared = 0
    for one, other in combinations(scores.values(), 2):
        for a, b in permutations(one, 2):
            before, after = one[a] - other[a], one[b] - other[b]
            compared += 1
            turned += before * after < 0
            clear += before * after < 0 and min(abs(before), abs(after)) >= 1
    return turned, clear, compared


WITHOUT_EXTREME = r"\quad without R4"


def body(r, cells, only=("cup", "disc", "lesion"), taught=False, without_extreme=None):
    """Rows of the settings for which cells returns something, with a gap between kinds of target.

    The two rows of the single-rater models stand at the end if ``taught``.
    ``without_extreme`` gives the cells of one more row for the cup, without the rater who draws the largest cups and the models of that rater.
    """
    lines, last = [], None
    settings = [(s, t, block) for new in (False, True)[:1 + taught] for s, t, block in r.settings() if (s == "riga_taught") == new]
    for setting, structure, block in settings:
        if structure not in only or not (values := cells(setting, structure, block)):
            continue
        kind = structure if setting != "riga_taught" else setting
        if last not in (None, kind):
            lines.append(r"\addlinespace[2pt]")
        last = kind
        name = SKIN_NAMES.get(setting) or EYE_NAMES[setting] + (f", {structure}" if len(only) > 1 else "")
        rows = values if isinstance(values[0], list) else [values]
        lines += [" & ".join([name if i == 0 else "", *row]) + r" \\" for i, row in enumerate(rows)]
        if without_extreme and (setting, structure) == ("riga_taught", "cup"):
            lines.append(" & ".join([WITHOUT_EXTREME, *without_extreme(setting, structure, block)]) + r" \\")
    return "\n".join(lines) + "\n"


def heading(name, columns):
    return rf"\multicolumn{{{columns}}}{{@{{}}l}}{{\emph{{{name}}}}} \\"


def grouped(r, cells, only=tuple(KINDS), tumor=None):
    """Rows of the settings for which cells returns something, under a heading for each kind of target.

    The single-rater models stand behind the others. The cells of the pancreatic tumors, if given, make the last row.
    """
    lines = []
    for kind in only:
        found = [(SKIN_PAIRS.get(s) or EYE_NAMES[s], values) for s, st, block in sorted(r.settings(), key=lambda q: q[0] == "riga_taught")
                 if st == kind and (values := cells(s, st, block))]
        if found:
            lines += [r"\addlinespace[3pt]"] * bool(lines) + [heading(KINDS[kind], 1 + len(found[0][1]))]
            lines += [" & ".join([rf"\quad {name}", *values]) + r" \\" for name, values in found]
    if tumor:
        lines += [r"\addlinespace[3pt]", " & ".join([r"\emph{Pancreatic tumors}", *tumor]) + r" \\"]
    return "\n".join(lines) + "\n"


def data(r):
    """Images, raters and trained models of every setting, with the disc and the cup in one row."""
    row = lambda *cells: " & ".join([r"\quad " + cells[0], *cells[1:]]) + r" \\"
    # Four architectures learn from every rater and six on every scanner of the brain, with three seeds each.
    each = lambda models, groups, name: rf"({len(models) // groups} $\times$ {groups} {name}) $\times$ 3"
    gap, eyes, single, skin = r"\addlinespace[3pt]", [], [], []
    for s, st, block in r.settings():
        if st == "lesion":
            images = r.d["skin_reference_change"]["pairs"][s[5:]]["images"]
            skin.append(row(SKIN_PAIRS[s], f"{TRAINING_IMAGES[s]:,}", f"{images:,}", "2 methods", "5 $\\times$ 3"))
        elif st == "cup":
            raters = len(block["raters"])
            numbers = f"{TRAINING_IMAGES[s]:,}", f"{block['images']:,}", str(raters)
            if s == "riga_taught":
                single.append(row(EYE_NAMES["riga"], *numbers, each(block["models"], raters, "raters")))
            else:
                eyes.append(row(EYE_NAMES[s], *numbers, f"{len(block['models'])} $\\times$ 5"))
    tumor, white = r.d["tumor_change"], r.d["wmh_reference_change"]["settings"]["all"]
    raters = len(tumor["raters"])
    return "\n".join([
        heading("The twelve retinal settings: optic disc and cup, models trained on the majority vote", 5), *eyes, gap,
        heading("Optic disc and cup, single-rater models", 5), *single, gap,
        heading("Skin lesions", 5), *skin, gap,
        heading("Pancreatic tumors, single-rater models (numbers of patients)", 5),
        row("CURVAS-PDACVI", str(TUMOR_TRAINING), str(tumor["cases"]), str(raters), each(tumor["models"], raters, "raters")), gap,
        heading("White-matter lesions (numbers of patients)", 5),
        row("WMH 2017", r"3 $\times$ 30", rf"3 $\times$ {white['cases'] // 3}", "3", each(white["models"], 3, "scanners"))]) + "\n"


def outlines(r):
    """Dice between an outline and the ellipse with its center, second moments and area: median, and where the middle 80 percent lie."""
    b = r.d["outline_shape"]["outlines"]
    shown = lambda key: f"{number(b[key]['p50'])} ({number(b[key]['p10'])} to {number(b[key]['p90'])})"
    eye = {"REFUGE, training camera": "refuge_source", "REFUGE, new camera": "refuge", "Ch\\'ak\\d{s}u": "refuge_to_chaksu", "RIGA+": "riga"}
    skin = {"ISIC, polygon": "T1", "ISIC, semi-automatic": "T2", "ISIC, automatic": "T3"}
    rows = [[name, shown(f"{s}/disc"), shown(f"{s}/cup")] for name, s in eye.items()] + [[name, shown(f"skin/{s}"), ""] for name, s in skin.items()]
    return "".join(" & ".join(row) + r" \\" + "\n" for row in rows)


def average_block(r, s, st):
    """The step of size and position in two parts, with the reversals that each step brings."""
    a = r.d["average_step"]
    return a["skin"][s[5:]]["bce"] if st == "lesion" else a["settings"].get(s, {}).get(st)


def steps(r):
    """The two steps and the control in the main settings, for the single-rater models, on skin lesions and on tumors."""
    def row(name, gaps, typical):
        x = gaps["size_position"]
        return " & ".join([name, points(typical), number(left(gaps["shape"]["share_pct"]), 0), ranged(x["left_pct"], x["left_ci95_pct"]),
                           number(left(gaps["random_pixels"]["share_pct"]), 0)]) + r" \\"

    lines = []
    for title, target, single in STEP_GROUPS:
        lines.append(heading(title, 5))
        for s, st, block in r.settings():
            gaps = block["gaps"]["all"]
            typical = gaps["size_position"]["actual_rms_pp"]
            if st == target and (s == "riga_taught") == single and typical >= MAIN:
                lines.append(row(rf"\quad {SKIN_PAIRS.get(s) or EYE_NAMES['riga' if single else s]}", gaps, typical))
        lines.append(r"\addlinespace[3pt]")
    tumor = r.d["tumor_change"]
    lines.append(row(r"\emph{Pancreatic tumors}", tumor["gaps"]["all"], tumor["coefficient"]["by_median_volume"]["all"]["actual_rms_pp"]))
    return "\n".join(lines) + "\n"


def redraws(r, group, taught=False):
    """Size of the two steps between two raters and of the control, and the share of the change that the average size and position bring.

    A redraw that takes the size and position leaves the part from shape, and one that takes the shape leaves the part from size and position.
    The share is a least-squares part, so that moves of the gaps in other directions do not count as a part of the change.
    """
    def cells(s, st, block, group=group):
        x = block["gaps"].get(group)
        if not x:
            return None
        sp, habit = x["size_position"], ((average_block(r, s, st) or {}).get("gaps", {}).get(group) or {}).get("average")
        return [points(sp["actual_rms_pp"]), number(left(x["shape"]["share_pct"]), 0),
                ranged(sp["left_pct"], sp["left_ci95_pct"]), number(left(x["random_pixels"]["share_pct"]), 0),
                ranged(habit["part_pct"], habit["part_ci95_pct"]) if habit else NONE]
    return body(r, cells, taught=taught, without_extreme=lambda *setting: cells(*setting, group="core"))


def between_models(r):
    """How much of the change comes from the size and position of the two models, from their shapes, and from as many random pixels."""
    def cells(s, st, _):
        out = []
        for group in ("all", "no_failed"):
            taken = r.on_models(s, st, "swapped_predictions", group, "borrowed")
            if not taken:
                return None
            shape = taken["size_position"]
            out += [number(taken["shape"]["left_pct"], 0), ranged(shape["left_pct"], shape["left_ci95_pct"]),
                    number(taken["random_pixels"]["left_pct"], 0)]
        return out
    return body(r, cells)


def one_property(r):
    """Change that is left when the first step matches only the area or only the center of each image."""
    def cells(s, st, block):
        return [number(left(block["gaps"][group][way]["share_pct"]), 0)
                for group in ("all", "no_failed") for way in ("size", "position", "size_position")]
    return body(r, cells)


def reversal_cells(x):
    """All, after size and position, and after as many random pixels, for reversals, clear reversals and first places.

    For all reversals, also how many are there after size and position but not in the end.
    """
    first = x["size_and_position"]
    counts = [x["order_reversed"], first["order_reversed"], first["order_reversed_only_midway"], x["random_pixels"]["order_reversed"]]
    counts += [some[kind] for kind in ("clearly_reversed", "first_place_changed") for some in (x, first, x["random_pixels"])]
    return [f"{found['count']:,}" for found in counts]


def reversals(r):
    def cells(s, st, _, group="all"):
        block = average_block(r, s, st)
        return block and reversal_cells(block["reversals"][group])

    each = body(r, cells, taught=True, without_extreme=lambda *setting: cells(*setting, group="core"))
    pooled = r.d["average_step"]["reversals"]              # without the single-rater models
    rows = [("All twelve retinal settings", pooled["eye"]["all"]), (r"\quad without the U-Net from scratch", pooled["eye"]["no_failed"]),
            ("All pairs of skin outlines", pooled["skin"]["all"]), (r"\quad without the U-Net from scratch", pooled["skin"]["no_failed"])]
    return each + r"\midrule" + "\n" + "".join(" & ".join([name, *reversal_cells(x)]) + r" \\" + "\n" for name, x in rows)


def rankings(r):
    def cells(s, st, _):
        out = []
        for group in ("all", "no_failed"):
            c = r.on_models(s, st, "changed_predictions", group)
            if not c:
                return None
            for version in ("as_drawn", "rater_size_position"):
                x = c[version]
                out += [ranged(x["loss_max_pp"], x["loss_max_ci95_pp"] if group == "all" else None, None), number(x["rank_agreement_tau"], 2)]
        return out
    return body(r, cells)


def choosing(r):
    """Mean and largest loss of Dice under one rater when the first place under another rater is kept.

    The single-rater models have no U-Net from scratch among them, so that their rows end after the first half.
    """
    def cells(s, st, _):
        out = []
        for group in ("all", "no_failed")[:2 - (s == "riga_taught")]:
            c = r.on_models(s, st, "changed_predictions", group)
            if not c:
                return None
            plain, matched = c["as_drawn"], c["rater_size_position"]
            out += [points(x) for x in (plain["loss_mean_pp"], plain["loss_max_pp"], matched["dice_loss_mean_pp"], matched["dice_loss_max_pp"])]
        return out
    return body(r, cells, taught=True)


def new_rater(r, group, only, at_home=False):
    """What a new rater gains when one model is kept, the one that leads on the test images or, ``at_home``, on the data that it learned from."""
    tuned = {} if at_home else r.d["fine_tuning"]["settings"]

    def cells(s, st, _):
        b = (r.on_models(s, st, "resized_for_a_rater", "groups") or {}).get(group)
        if at_home:
            b = (b or {}).get("chosen_on_training_data")
        if not b:
            return None
        g = b["gain"]

        def few(way, ci=False):
            x = g.get(way, {}).get("few", {}).get("5", {})
            return ranged(x.get("mean_pp"), x.get("ci95_pp") if ci else None, None)

        everyone = lambda way: points(g[way]["all_images"]["mean_pp"])
        tune = tuned.get(s, {}).get("fixed", {}).get(group, {}).get("fine_tuned", {}) if st == "cup" else {}
        return [number(b["keep_pct"]), everyone("best_model"), few("threshold"), few("resized", ci=True), everyone("resized"),
                ranged(tune.get("mean_pp"), tune.get("ci95_pp"), None)]
    return body(r, cells, only)


def adapting(r):
    """What a new rater gains from another model, a threshold, resizing and fine-tuning, for the cup, the skin and the tumors.

    Of the single-rater models, those that had learned from the new rater are neither kept nor switched to.
    """
    tuned = r.d["fine_tuning"]["settings"]

    def row(groups, switched=None, tune=None):
        b = groups["all"]
        few = lambda way: b["gain"].get(way, {}).get("few", {}).get("5", {})
        return [number(b["keep_pct"]), points(b["gain"]["best_model"]["all_images"]["mean_pp"] if switched is None else switched),
                points(few("threshold").get("mean_pp")), ranged(few("resized")["mean_pp"], few("resized")["ci95_pp"], None),
                points(b["gain"]["resized"]["all_images"]["mean_pp"]), ranged(tune["mean_pp"], tune["ci95_pp"], None) if tune else NONE]

    def cells(s, st, _):
        groups = r.on_models(s, st, "resized_for_a_rater", "groups")
        if s == "riga_taught":
            return row(groups, r.d["taught_models"][st]["switching"]["all"]["models_of_other_raters_pp"])
        return row(groups, tune=tuned[s]["fixed"]["all"]["fine_tuned"] if st == "cup" and s in tuned else None)

    tumor = r.d["tumor_change"]
    return grouped(r, cells, ("cup", "lesion"),
                   row(tumor["resized_for_a_rater"]["groups"], tumor["switching"]["all"]["models_of_other_raters_pp"]))


def leaderboard(r, setting="refuge", structure="cup", raters=("R1", "R7")):
    """The six models of one setting as a benchmark with the majority vote would rank them, and what the raters with the largest and
    the smallest outlines would say. The last row is for circles that have the center and the area of the reference."""
    models = r.on_models(setting, structure, "matched_scores", "all", "models")
    under = r.on_models(setting, structure, "changed_predictions", "all", "as_drawn", "scores_pct")
    lines = [" & ".join([MODEL_NAMES[name], number(x["dice_pct"]), number(x["matched_dice_pct"]), number(x["size_relative_to_reference"], 2),
                         number(x["empty_pct"]), *(number(under[name][rater]) for rater in raters)]) + r" \\"
             for name, x in sorted(models.items(), key=lambda q: -q[1]["dice_pct"])]
    circle = r.d["outline_shape"]["circles"]["references"][f"{setting}/{structure}"]["majority"]
    last = " & ".join(["Circle", NONE, number(circle), *[NONE] * (2 + len(raters))]) + r" \\"
    return "\n".join([*lines, r"\addlinespace[2pt]", last]) + "\n"


def leaders(r):
    """Which models lead as the outlines of the majority vote grow from half to twice their size, with the relative size of each, and how
    many changes of first place go to a model that draws larger, for the vote and every rater, between the smallest and the largest rater."""
    found = r.d["winner_by_size"]["settings"]

    def cells(s, st, _):
        if s not in found or s == "riga_taught":
            return None
        block, models = found[s][st], r.on_models(s, st, "matched_scores", "all", "models")
        near = [x["total_area"] for x in sizes.changes_in_range(r.d, s, st, "all")]
        vote = block["groups"]["all"]["starts"][sizes.MAJORITY]
        grown = [x - vote["x"] for x in block["level_x"][sizes.MAJORITY]]
        firsts = [q["model"] for q in vote["segments"] if grown[q["to_level"]] >= -math.log(2) and grown[q["from_level"]] <= math.log(2)]
        return [r"$\to$ ".join(f"{MODEL_NAMES[m]} ({number(models[m]['size_relative_to_reference'], 3)}) " for m in firsts).strip(),
                f"{sum(near)} of {len(near)}" if near else NONE]
    return grouped(r, cells, ("cup", "disc"))


def published(r):
    """Published scores of models that each learned from one rater: actual and expected typical change, and how the actual changes agree
    with the expected ones and with the reading that a model scores best under the rater that it learned from."""
    lines = []
    for key, name in PUBLISHED.items():
        x = r.d["published_tables"]["tables"][key]
        largest, smallest = max(x["rater_sizes"]), min(x["rater_sizes"])
        lines.append(" & ".join([name, number(x["mean_score_pct"]), number(100 * (largest / smallest - 1), 0), points(x["actual_rms_pp"]),
                                 points(x["expected_rms_pp"]), number(x["correlation"], 2), number(x["own_teacher_correlation"], 2)]) + r" \\")
    return "\n".join(lines) + "\n"


def new_data(r):
    """Actual and expected change, the largest loss before and after matching, and what helps a new rater.

    Outputs are resized by the distance to their outline and in the order of the model's probabilities.
    Matching gives the outputs for white matter lesions the total volume of the rater.
    On RIGA+, models that had learned from the new rater are neither kept nor switched to.
    """
    def row(name, sizes, versions, matched, gain, switched):
        five = [gain.get(way, {}).get("few", {}).get("5", {}) for way in ("resized", "resized_by_probability")]
        return " & ".join([name, points(sizes["actual_rms_pp"]), points(sizes["expected_rms_pp"]), points(versions["as_drawn"]["loss_max_pp"]),
                           points(versions[f"rater_{matched}"]["loss_max_pp"]), points(switched),
                           *(ranged(x.get("mean_pp"), x.get("ci95_pp"), None) for x in five)]) + r" \\"
    lines = []
    for st, group in (("cup", "all"), ("cup", "core"), ("disc", "all")):
        block = r.model["riga_taught"][st]
        lines.append(row(f"{EYE_NAMES['riga_taught']}, {st}" if group == "all" else WITHOUT_EXTREME,
                         r.d["coefficient"]["settings"]["riga_taught"][st]["groups"][group],
                         block["changed_predictions"][group], "size_position", block["resized_for_a_rater"]["groups"][group]["gain"],
                         r.d["taught_models"][st]["switching"][group]["models_of_other_raters_pp"]))
    # The architectures of the single-rater models after training on the majority vote.
    vote = r.d["coefficient"]["settings"]["riga"]["cup"]["groups"]["taught_architectures"]
    lines.insert(2, " & ".join([r"\quad trained on the majority vote", points(vote["actual_rms_pp"]), points(vote["expected_rms_pp"]),
                                *[NONE] * 5]) + r" \\")
    tumor = r.d["tumor_change"]
    lines.append(r"\addlinespace[2pt]")
    for group, name in (("all", "Pancreatic tumors"), ("core", r"\quad without R5")):
        lines.append(row(name, tumor["coefficient"]["by_median_volume"][group], tumor["changed_predictions"][group], "size_position",
                         tumor["resized_for_a_rater"]["groups"][group]["gain"], tumor["switching"][group]["models_of_other_raters_pp"]))
    lines.append(r"\addlinespace[2pt]")
    for scanner in SCANNERS:
        b = r.d["wmh_reference_change"]["settings"][scanner]
        gain = b["resized_for_a_rater"]["all"]["gain"]
        maker = SCANNERS[scanner].split(",")[0]
        lines.append(row(f"White-matter lesions, {maker}", b["size_product"]["all"], b["changed_predictions"]["all"], "size", gain,
                         gain["best_model"]["all_images"]["mean_pp"]))
    return "\n".join(lines) + "\n"


def tumors(r):
    """The change of rater on pancreatic tumors, with a column for all patients and models and one for each part of them."""
    t = r.d["tumor_change"]
    columns = [(t, "all"), (t["drawn_in_one_place"], "all"), (t, "core"), (t, "two_architectures")]
    line = lambda label, show: " & ".join([label, *(show(b, g) for b, g in columns)]) + r" \\"
    step = lambda b, g, name: b["gaps"][g][name]
    change = lambda way, key: lambda b, g: points(b["coefficient"][way][g][key])

    def habit(b, g):
        x = b["average_step"]["gaps"][g]["average"]
        return ranged(x["part_pct"], x["part_ci95_pct"])

    def in_proportion(b, g):
        x = b["scaled_in_proportion"]["gaps"][g]
        return f"{number(x['size_position']['left_pct'], 0)}, {number(left(x['random_pixels']['share_pct']), 0)}"

    def turned_in_proportion(b, g):
        x = b["scaled_in_proportion"]["reversals"][g]["size_and_position"]
        return ", ".join(str(x[kind]["count"]) for kind in ("order_reversed", "clearly_reversed", "first_place_changed"))

    def turned(kind):
        """All of them, those already there after the first step, and those there after as many random voxels."""
        def show(b, g):
            x = b["average_step"]["reversals"][g]
            return f"{x[kind]['count']}, {x['size_and_position'][kind]['count']}, {x['random_pixels'][kind]['count']}"
        return show

    def toward(b, g):
        x = b["gaps_toward_the_larger_model"][g]
        return f"{x['of_these']} of {x['changes_of_at_least_1pp']}"

    return "\n".join([
        line("Patients", lambda b, g: str(b["cases"])),
        line("Models, raters", lambda b, g: f"{len(b['spread'][g]['model_sizes'])}, {len(b['spread'][g]['rater_sizes'])}"),
        line("Typical change (points)", change("by_median_volume", "actual_rms_pp")),
        line(r"\quad expected from the sizes in the median patient", change("by_median_volume", "expected_rms_pp")),
        line(r"\quad expected from the total volumes", change("by_total_volume", "expected_rms_pp")),
        line(r"\quad with the raters shuffled in every patient", lambda b, g: points(b["shuffled_names"][g]["shuffled_rms_pp"]["p95"])),
        r"\addlinespace[2pt]",
        line(r"Moved by size and position (\%)", lambda b, g: number(left(step(b, g, "shape")["share_pct"]), 0)),
        line(r"Moved by shape (\%)", lambda b, g: ranged(step(b, g, "size_position")["left_pct"], step(b, g, "size_position")["left_ci95_pct"])),
        line(r"\quad random pixels", lambda b, g: number(left(step(b, g, "random_pixels")["share_pct"]), 0)),
        line(r"\quad both, scaled in proportion", in_proportion),
        line(r"Share of the change from habit (\%)", habit),
        r"\addlinespace[2pt]",
        line("Reversals: all, after step 1, after step 1 of the control", turned("order_reversed")),
        line(r"\quad undone by the change of shape",
             lambda b, g: str(b["average_step"]["reversals"][g]["size_and_position"]["order_reversed_only_midway"]["count"])),
        line(r"\quad clear ones", turned("clearly_reversed")),
        line("Changes of first place, in the same way", turned("first_place_changed")),
        line(r"\quad all three after step 1, scaled in proportion", turned_in_proportion),
        line("Changes of 1 point or more that favor the model the sizes name", toward)]) + "\n"


def worse(x):
    """How many of some cases end below the unchanged model, in percent, and what these lose on average."""
    return [number(x["worse_pct"], 0), points(x["loss_of_worse_pp"])] if x["cases"] else [NONE, NONE]


def few_images(r):
    """Share of cases, expected and actual gain, and how many end worse, for the cup and for skin lesions side by side.

    By the number of outlined images first, then for five images by the gain that they predict.
    """
    pools = [r.d["model_change"]["outcomes"][st]["all"] for st in ("cup", "lesion")]

    def row(name, blocks):
        cells = [[number(100 * x["cases"] / cases, 0), points(x.get("expected_pp")), points(x.get("gain_pp")), *worse(x)] if x else [NONE] * 5
                 for x, cases in blocks]
        return " & ".join([name, *sum(cells, [])]) + r" \\"

    lines = [row(rf"$K={k}$", [(x := p["resized"].get(k), x and x["cases"]) for p in pools]) for k in pools[0]["resized"]]
    found = [p["by_expected_gain"]["5"] for p in pools]
    lines += [r"\addlinespace[2pt]", r"\multicolumn{11}{@{}l}{\emph{$K=5$, by the expected gain}} \\"]
    for bands in zip(*found):
        lo, hi = bands[0]["from_pp"], bands[0]["to_pp"]
        label = f"below {hi:g}" if not lo else f"{lo:g} to {hi:g}" if hi else f"above {lo:g}"
        lines.append(row(rf"\quad {label}", [(x, sum(b["cases"] for b in every)) for x, every in zip(bands, found)]))
    return "\n".join(lines) + "\n"


def few_images_by_setting(r):
    """Five outlined images in every setting: share of cases, expected and actual gain and how many end worse, for three bands
    of the expected gain."""
    def cells(s, st, _):
        bands, row = r.on_models(s, st, "resized_for_a_rater", "groups", "all", "by_expected_gain", "5"), []
        for lo, hi in ((0, 1), (1, 4), (4, float("inf"))):
            x = pooled([b for b in bands if lo <= b["from_pp"] < hi])
            share = 100 * x["cases"] / sum(b["cases"] for b in bands)
            row += [number(share, 0), points(x["expected_pp"]), points(x["gain_pp"]), number(x["worse_pct"], 0)]
        return row
    return body(r, cells, ("cup", "lesion"))


def orders(r):
    """The gain from five outlined images in each order of the pixels, and in the order that does better on these images.

    For the brain the by-distance block also holds the other two, and all start from the same outputs.
    """
    ways = ("resized", "resized_by_probability", "resized_in_either_order")

    def five(gain):
        found = [gain.get(way, {}).get("few", {}).get("5", {}) for way in ways]
        return [ranged(x.get("mean_pp"), x.get("ci95_pp"), None) for x in found]

    text = body(r, lambda s, st, _: five(r.on_models(s, st, "resized_for_a_rater", "groups")["all"]["gain"]))
    white = r.d["wmh_reference_change"]["settings"]
    rows = [" & ".join([f"White-matter lesions, {SCANNERS[s]}", *five(white[s]["resized_for_a_rater"]["all"]["gain"])]) + r" \\" for s in SCANNERS]
    return text + "".join(line + "\n" for line in [r"\addlinespace[2pt]", *rows])


def cup_to_disc(r):
    """How far the ratios of two raters lie apart, the error of the kept model as it is and resized, and how five images change it."""
    lines = []
    found = r.d["cup_to_disc"]["settings"]
    for s in sorted(found, key=lambda name: (name == "riga_taught", list(EYE_NAMES).index(name))):
        if s == "riga_taught":
            lines.append(r"\addlinespace[2pt]")
        x, moved = found[s]["error"], found[s]["change_of_error"]["5"]
        lines.append(" & ".join([EYE_NAMES[s], number(found[s]["between_two_raters"], 3),
                                 *(number(x[way]["mean"], 3) for way in ("as_drawn", "5", "10", "all_images")),
                                 ranged(moved["mean"], moved["ci95"], 3)]) + r" \\")
    return "\n".join(lines) + "\n"


def by_scanner(rows):
    """Lines of a table with a column for each scanner. ``rows`` holds pairs of a label and what to show for a scanner, or a heading alone."""
    lines = []
    for label, *cell in rows:
        if cell:
            lines.append(" & ".join([label, *(cell[0](s) for s in SCANNERS)]) + r" \\")
        else:
            lines += [r"\addlinespace[3pt]", rf"\multicolumn{{{len(SCANNERS) + 1}}}{{@{{}}l}}{{{label}}} \\"]
    return "\n".join(lines) + "\n"


def lesion_changes(r):
    """How far apart the models score, how a change of rater moves their gaps, and what matching volumes leaves of it and of the
    disagreement between raters."""
    settings = r.d["wmh_reference_change"]["settings"]
    versions = lambda s, group="all": settings[s]["changed_predictions"][group]
    product = lambda key: lambda s: points(settings[s]["size_product"]["all"][key])

    def reversals(without=None):
        def show(s):
            scores = {name: row for name, row in versions(s)["as_drawn"]["scores_pct"].items() if name.split("/")[1] != without}
            turned, clear, compared = reversed_orders(scores)
            return f"{turned} of {compared}, {clear} clearly"
        return show

    def loss(group):
        return lambda s: ranged(versions(s, group)["as_drawn"]["loss_max_pp"], versions(s, group)["as_drawn"]["loss_max_ci95_pp"], None)

    def matched(way):
        return lambda s: ranged(versions(s)[way]["left_pct"], versions(s)[way]["left_ci95_pct"])

    def redrawn(method):
        def show(s):
            x = settings[s]["gaps"][method]
            return ranged(left(x["share_pct"]), [left(v) for v in reversed(x["share_ci95_pct"])])
        return show

    def disputed(method, part=None):
        def show(s):
            x = settings[s]["rater_agreement"]["disagreement_left_pct"][method]
            x = x[part] if part else x
            return ranged(x["value"], x["ci95"])
        return show

    def trained(here, reading):
        """A reading of the six models trained on this scanner, or of the models from each of the other two."""
        def show(s):
            found = r.d["wmh_reference_change"]["training"][s]["trained_on"]
            return " and ".join(reading(x) for own, x in found.items() if (own == s) == here)
        return show

    wider = lambda x: number(100 * x["model_max_min"]["value"] - 100, 0)
    moved = lambda x: points(x["actual_rms"]["value"])

    names = ("the total volume", "the volume of every lesion", "which lesions there are", "all three, and the center of every lesion")
    steps = dict(zip(("size", "lesion_size", "presence", "lesion_all"), (r"\quad " + name for name in names)))
    return by_scanner([
        ("Comparisons whose order is reversed", reversals()),
        (r"\quad without the U-Net from scratch", reversals("unet_scratch")),
        ("Largest loss (points)", loss("all")),
        (r"\quad without the U-Net from scratch", loss("no_failed")),
        ("Gap between two models (points)", lambda s: number(versions(s)["as_drawn"]["gap_rms_pp"])),
        ("Typical change (points)", product("actual_rms_pp")),
        (r"\quad expected from the total volumes", product("expected_rms_pp")),
        (r"\quad correlation of expected and actual changes", lambda s: number(settings[s]["gap_law"]["all"]["expected"]["size"]["correlation"], 2)),
        (r"\quad part that stretches or shrinks all gaps alike (\%)",
         lambda s: ranged(versions(s)["as_drawn"]["stretch_pct"], versions(s)["as_drawn"]["stretch_ci95_pct"])),
        ("Six models trained on this scanner",),
        (r"\quad largest above smallest total volume (\%)", trained(True, wider)),
        (r"\quad typical change (points)", trained(True, moved)),
        ("Six models trained on each of the other two",),
        (r"\quad largest above smallest total volume (\%)", trained(False, wider)),
        (r"\quad typical change (points)", trained(False, moved)),
        (r"Typical change that is left (\%) once every output has the rater's total volume",),
        (r"\quad resized by distance", matched("rater_size")),
        (r"\quad resized by probability", matched("rater_size_by_probability")),
        (r"Typical change that is left (\%) once one rater's outlines take from the other's",),
        *((name, redrawn(method)) for method, name in steps.items()),
        (r"Voxels on which the raters disagree that are left (\%) once one's outlines take from the other's",),
        (steps["size"], disputed("size")),
        (r"\qquad where they shrink", disputed("size", "where_b_is_smaller")),
        (r"\qquad where they grow", disputed("size", "where_b_is_larger")),
        *((name, disputed(method)) for method, name in steps.items() if method != "size"),
    ])


def lesion_gains(r):
    """Expected and actual gain where the volumes differ by a factor below 1.5, and how many of the voxels that join a growing output are right."""
    law = r.d["wmh_reference_change"]["law"]
    close = lambda s, kind: law[s][kind]["up_to_1.5"]
    right = lambda key: lambda s: number(law[s]["right_among_added_pct"].get(key), 0)

    def way(kind):
        return [(r"\quad gain (points)", lambda s: points(close(s, kind).get("gain_pp"))),
                (r"\quad error of the law (points)", lambda s: points(close(s, kind).get("rms_error_pp"))),
                (r"\quad correlation of expected and actual gain", lambda s: number(close(s, kind).get("correlation"), 2))]

    return by_scanner([
        ("Combinations of a model and a rater", lambda s: str(close(s, "size_by_median")["rows"])),
        ("Gain that the law expects (points)", lambda s: points(close(s, "size_by_median").get("expected_gain_pp"))),
        ("Resized by distance",), *way("size_by_median"),
        ("Resized by probability",), *way("size_by_probability"),
        (r"Lesion among the voxels that join an output (\%), where the rater draws at least 1.22 times as large",),
        (r"\quad combinations", lambda s: str(law[s]["right_among_added_pct"]["rows"])),
        (r"\quad next to the outline", right("by_distance")),
        (r"\quad most probable to the model", right("by_probability")),
        (r"\quad needed for the gain that the law expects", right("by_the_law")),
    ])


def scores(r, only, columns=7):
    """Every model against the common reference: Dice, matched Dice, relative size and the percentage of empty outputs if there are any,
    then its Dice under each rater, one column per rater.

    A setting with fewer raters leaves the last columns empty. On skin images the raters are the two drawing
    methods, the first of which is the reference.
    The last row of a setting is for circles with the center and the area of the reference, which have a matched Dice alone.
    """
    lines, circles = [], r.d["outline_shape"]["circles"]["references"]
    for s, st, _ in r.settings():
        models = r.on_models(s, st, "matched_scores", "all", "models")
        if st not in only or s == "riga_taught" or not models:
            continue
        under = r.on_models(s, st, "changed_predictions", "all", "as_drawn", "scores_pct")
        lines += [r"\addlinespace[3pt]"] * bool(lines)
        lines.append(rf"\multicolumn{{{5 + columns}}}{{@{{}}l}}{{{SKIN_NAMES.get(s) or f'{EYE_NAMES[s]}, {st}'}}} \\")
        for name, x in models.items():
            each = [number(v) for v in under[name].values()]
            lines.append(" & ".join([rf"\quad {MODEL_NAMES[name.split('/')[-1]]}", number(x["dice_pct"]), number(x["matched_dice_pct"]),
                                     number(x["size_relative_to_reference"], 2), number(x["empty_pct"]) if x["empty_pct"] else "",
                                     *each, *[""] * (columns - len(each))]) + r" \\")
        circle = next(iter(circles[s.replace("skin_", "skin/") if s in SKIN_NAMES else f"{s}/{st}"].values()))
        lines.append(" & ".join([r"\quad \emph{Circle}", "", number(circle), *[""] * (2 + columns)]) + r" \\")
    return "\n".join(lines) + "\n"


def beside_the_circle(r):
    """Dice under a rater, averaged over the raters, of what has taken the size and position of this rater: the outlines of the others, a circle
    (a ball for the tumors) and the outputs of the best model."""
    found = r.d["outline_shape"]["beside_the_circle"]["raters"]

    def cells(x, versions):
        best = max(sum(row.values()) / len(row) for row in versions["all"]["rater_size_position"]["scores_pct"].values())
        gap = x["difference_pp"]
        return [number(x["other_raters_pct"]), number(x["circle_pct"]), ranged(gap["value"], gap["ci95"], None), number(best)]

    def setting(s, st, _):
        x, versions = found.get(s.replace("skin_", "skin/") if s in SKIN_NAMES else f"{s}/{st}"), r.on_models(s, st, "changed_predictions")
        return cells(x, versions) if x and versions else None

    tumor = r.d["tumor_change"]
    last = " & ".join(["Pancreatic tumors", *cells(tumor["beside_the_ball"], tumor["changed_predictions"])])
    return body(r, setting) + r"\addlinespace[2pt]" + "\n" + last + " \\\\\n"


def scores_white_matter(r):
    """The 18 models of the brain by the scanner they were trained on, with five columns for each test scanner."""
    white = r.d["wmh_reference_change"]["settings"]
    shown = [white[s] for s in SCANNERS]
    lines = []
    for trained_on, name in SCANNERS.items():
        lines += [r"\addlinespace[3pt]"] * bool(lines)
        lines.append(rf"\multicolumn{{{1 + 5 * len(shown)}}}{{@{{}}l}}{{Trained on {name}}} \\")
        for model in sorted(MODEL_NAMES):
            key, row = f"{trained_on}/{model}", [rf"\quad {MODEL_NAMES[model]}"]
            for block in shown:
                x = block["matched_scores"]["all"]["models"][key]
                row += [*(number(v) for v in block["changed_predictions"]["all"]["as_drawn"]["scores_pct"][key].values()),
                        number(x["matched_dice_pct"]), number(x["size_relative_to_reference"], 2)]
            lines.append(" & ".join(row) + r" \\")
    return "\n".join(lines) + "\n"


def fine_tuning_parts(r):
    """The gain from fine-tuning, what of it comes from sizes, positions and shapes, and the gain from resizing on the same draws."""
    lines = []
    for s, block in r.d["fine_tuning"]["settings"].items():
        for group, x in block["fixed"].items():
            name = EYE_NAMES[s] if group == "all" else r"\quad without R1 and R7"
            parts = (points(x[key]["mean_pp"]) for key in ("fine_tuned", "from_size", "from_shift", "from_every_image", "from_shape", "resized"))
            gap = x["fine_tuned_minus_resized"]
            lines.append(" & ".join([name, *parts, ranged(gap["mean_pp"], gap["ci95_pp"], None)]) + r" \\")
    return "\n".join(lines) + "\n"


def where_points_go(r):
    def cells(s, st, _):
        b = r.on_models(s, st, "kept_model_ladder", "all")
        if not b:
            return None
        score = b["score_pct"]
        return [number(score["as_drawn"]), *(points(v["mean_pp"]) for v in b["gain_of_rung"].values()), number(100 - score["every_image"])]
    return body(r, cells)


def expected(r):
    """The change that the two spreads of size predict and the actual one, with the three organs in CT at the end."""
    def columns(groups):
        out = [number(100 * groups["all"]["rater_spread"])]
        for g in ("all", "no_failed"):
            b = groups[g]
            out += [number(b["c0_pp"], 0), number(100 * b["model_spread"]), points(b["expected_rms_pp"]),
                    points(b["actual_rms_pp"]), number(b["actual_over_expected"], 2)]
        return out

    def cells(s, st, _):
        groups = r.d["coefficient"]["settings"].get(s, {}).get(st, {}).get("groups")
        return columns(groups) if groups else None
    organs = [" & ".join([ORGANS[name], *columns(b["groups"])]) + r" \\" for name, b in r.d["abdominal_ct"]["organs"].items()]
    return body(r, cells) + "\n".join([r"\addlinespace[2pt]", *organs]) + "\n"


def elongation(r):
    """Distances between raters and between models in log size and in elongation, and the change of the gaps that the law expects
    from elongation against what the step of shape moves, for all models and without the failed one if it is among them."""
    def cells(s, st, _):
        groups = r.d["elongation"]["settings"].get(s, {}).get(st)
        if not groups:
            return None
        x = groups["all"]
        out = [number(100 * x["log_size_between_raters"]), number(100 * x["log_size_between_models"]),
               *(number(100 * x[key]["value"]) for key in ("between_raters", "between_models"))]
        for block in (x, groups["no_failed"] if s != "riga_taught" else None):
            out += [number(block[key]["value"], 2) if block else "" for key in ("expected_rms_pp", "shape_rms_pp", "correlation")]
        return out
    return body(r, cells, taught=True)


RATIOS = {"size_by_median": "median_area_ratio", "size": "area_of_rater_over_model"}


def mismatches(r, st, taught=False):
    """Every combination of a model and a rater for one kind of target."""
    return [x for s, structure, _ in r.settings() if structure == st and (s == "riga_taught") == taught
            for x in r.on_models(s, st, "size_mismatch", "rows")]


def far_apart(rows, kind, rater_larger):
    """The same summary where the rater draws more than 1.5 times as large as the model, or the model as the rater."""
    found = [(x[kind]["expected_gain_pp"], x[kind]["gain_pp"]) for x in rows
             if "all" in x["groups"] and (x[RATIOS[kind]] >= 1.5 if rater_larger else 1.5 * x[RATIOS[kind]] <= 1)]
    if not found:
        return {"rows": 0}
    expected, gain = (sum(column) / len(found) for column in zip(*found))
    return {"rows": len(found), "expected_gain_pp": expected, "gain_pp": gain, "rms_error_pp": (sum((g - e)**2 for e, g in found) / len(found))**.5}


def square_law(r):
    """Combinations of a model and a rater, expected and actual gain, error and correlation, with the median ratio and with that
    of the total areas."""
    kinds, lines = tuple(RATIOS), []

    def row(name, blocks):
        cells = (cell for x in blocks for cell in (str(x["rows"]), points(x.get("expected_gain_pp")), points(x.get("gain_pp")),
                                                   number(x.get("rms_error_pp"), 2), number(x.get("correlation"), 2)))
        return " & ".join([name, *cells]) + r" \\"

    def apart(rows):
        found = [(name, [far_apart(rows, kind, larger) for kind in kinds]) for larger, name in ((True, "rater larger"), (False, "rater smaller"))]
        return [row(rf"\quad above 1.5, {name}", blocks) for name, blocks in found if any(x["rows"] for x in blocks)]

    for st, plural in (("cup", "cups"), ("disc", "discs"), ("lesion", "lesions")):
        lines += [r"\midrule"] if lines else []
        for s, structure, _ in r.settings():
            if structure == st and s != "riga_taught" and (b := r.on_models(s, st, "size_mismatch", "groups", "all")):
                lines.append(row(SKIN_NAMES.get(s) or f"{EYE_NAMES[s]}, {st}", [b[kind] for kind in kinds]))
        pooled = [r.d["model_change"]["size_mismatch"][st]["all"][kind] for kind in kinds]
        lines += [r"\addlinespace[2pt]", row(f"All {plural}, factor below 1.5", [x["up_to_1.5"] for x in pooled])]
        for bands in zip(*(x["bands"] for x in pooled)):
            lo, hi = bands[0]["from_ratio"], bands[0]["to_ratio"]
            if hi:
                lines.append(row(rf"\quad {lo:g} to {hi:g}", bands))
        lines += apart(mismatches(r, st))
    new = [(f"{EYE_NAMES['riga_taught']}, {st}", r.d["model_change"]["size_mismatch"][f"taught_{st}"]["all"], mismatches(r, st, taught=True))
           for st in ("cup", "disc")]
    tumor = r.d["tumor_change"]
    new.append(("Pancreatic tumors", tumor["law"]["all"], tumor["size_mismatch"]["rows"]))
    lines.append(r"\midrule")
    for name, pooled, rows in new:
        lines += [row(f"{name}, below 1.5", [pooled[kind]["up_to_1.5"] for kind in kinds]), *apart(rows)]
    return "\n".join(lines) + "\n"


def metrics(r):
    blocks = r.d["other_metrics"]["settings"]

    def cells(s, st, _):
        b = blocks.get(s.removeprefix("skin_"), {}).get(st)
        if not b:
            return None
        x = b["groups"]["all"]["all_images"]
        return [" / ".join(number(left(x[m]["redraws"][way]["share_pct"]), 0) for way in ("size_position", "shape")) for m in METRICS]
    return body(r, cells)


TABLES = {
    "table1": data,
    "table3": steps,
    "table4": leaderboard,
    "tableS2": outlines,
    "tableS3_top": lambda r: redraws(r, "all", taught=True),
    "tableS3_bottom": lambda r: redraws(r, "no_failed"),
    "tableS4": reversals,
    "tableS5": one_property,
    "tableS6": tumors,
    "tableS7": lesion_changes,
    "tableS8": metrics,
    "tableS9": leaders,
    "tableS10_top": expected,
    "tableS10_bottom": elongation,
    "tableS11": published,
    "tableS12": square_law,
    "tableS13": lesion_gains,
    "tableS14": lambda r: scores(r, ("cup", "lesion")),
    "tableS15": lambda r: scores(r, ("disc",)),
    "tableS16": rankings,
    "tableS17": beside_the_circle,
    "tableS18": choosing,
    "tableS19": adapting,
    "tableS20_disc": lambda r: new_rater(r, "all", ("disc",)),
    "tableS20_cup_without_R1_R7": lambda r: new_rater(r, "core", ("cup",)),
    "tableS20_skin_without_failed_model": lambda r: new_rater(r, "no_failed", ("lesion",)),
    "tableS20_chosen_on_training_data": lambda r: new_rater(r, "all", ("cup", "disc"), at_home=True),
    "tableS20_chosen_on_training_data_without_R1_R7": lambda r: new_rater(r, "core", ("cup",), at_home=True),
    "tableS21": cup_to_disc,
    "tableS22_top": few_images,
    "tableS22_bottom": few_images_by_setting,
    "tableS23": fine_tuning_parts,
    "tableS24": where_points_go,
    "tableS25": between_models,
    "tableS26": orders,
    "tableS27": new_data,
    "tableS28": scores_white_matter,
}


def write(results, folder):
    """Write the rows of every table into ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in TABLES.items():
        (folder / f"{name}.tex").write_text(rows(Results(results)), encoding="utf-8", newline="\n")
