"""The question of the lemma matching plan: its labels, its stream, and how answers are scored."""

import hashlib
import itertools
import json
import random
import unittest
from fractions import Fraction
from functools import cache
from unittest import mock

from ananta.domains import sos
from ananta.rls.polynomial import Budget, compose
from ananta.sleb import data, matching, scored, tokens
from ananta.sleb.imitation import spelled
from ananta.sleb.library import standard

BANNED = scored.banned()


@cache
def drawn():
    return [matching.draw(f"test:{number}", BANNED) for number in range(150)]


@cache
def unseen():
    return [matching.case(*pair) for pair in scored.unseen()]


@cache
def standing():
    """The lemmas that K offers: Motzkin's, Choi-Lam's and Robinson's."""
    return [entry.target for entry in standard().entries if entry.base is None]


def made_from(item):
    return item.forms[item.right]


def every_slice():
    """All 625 slices, without the module's own shortcuts."""
    for i, j, k, m in itertools.product(range(-2, 3), repeat=4):
        yield tuple({power: Fraction(value) for power, value in (((1,), slope), ((0,), start))
                     if value} for slope, start in ((i, j), (k, m)))


def reader(arm, items, forms=lambda item, form: form):
    """Rows that hold the true answer to every question, for the lemmas that `forms` makes of
    those shown."""
    rows = []
    for item in items:
        shown = [forms(item, form) for form in item.forms]
        for turn, order in enumerate(matching.orders()):
            row = {"set": "K", "id": item.id, "turn": turn}
            if arm == "P":
                maps = matching.label(shown[turn], item.axis)
                said = " ".join(matching.answer(0, maps))
                row |= {"answer": said, "given": said, "none": 0.0 if maps is None else -9.0}
            else:
                slot = order.index(item.right)
                said = " ".join(matching.answer(slot, matching.label(shown[item.right],
                                                                     item.axis)))
                row |= {"answer": said, "given": said}
            rows.append(row)
    return rows


class Labels(unittest.TestCase):
    def test_the_slices_that_fit_are_those_of_a_full_enumeration(self):
        for item in [*drawn()[:12], *unseen()[::24]]:
            for form in item.forms:
                slow = [maps for maps in every_slice()
                        if compose(form, list(maps), 1, Budget()) == item.axis]
                fast = matching.fitting(form, item.axis)
                self.assertCountEqual(fast, slow)
                best = max(slow, key=lambda maps: [spelled(poly) for poly in maps], default=None)
                self.assertEqual(matching.label(form, item.axis), best)

    def test_the_rule_judges_a_slice_met_exactly_when_it_fits(self):
        rng = random.Random(0)
        slices = list(every_slice())
        for item in drawn()[:40]:
            form = item.forms[item.right]
            fits = matching.fitting(form, item.axis)
            for maps in [*fits, *rng.sample(slices, 5)]:
                self.assertEqual(matching.met(form, maps, item.axis), maps in fits)

    def test_a_question_shows_its_lemmas_by_slot_and_then_the_axis(self):
        axis = {(4,): Fraction(1), (2,): Fraction(-2), (0,): Fraction(1)}
        self.assertEqual(" ".join(matching.question(standing()[:2], axis)),
                         "[LIB] L0 a b : 1 a ^ 4 b ^ 2 + 1 a ^ 2 b ^ 4 - 3 a ^ 2 b ^ 2 + 1 "
                         "L1 a b : 1 a ^ 4 b ^ 2 - 3 a ^ 2 b ^ 2 + 1 b ^ 4 + 1 a ^ 2 "
                         "[OBL] x0 : 1 x0 ^ 4 - 2 x0 ^ 2 + 1 [ACT]")

    def test_an_answer_reads_back_and_anything_else_is_refused(self):
        for item in drawn():
            maps = matching.label(item.forms[item.right], item.axis)
            self.assertEqual(matching.read(matching.answer(item.right, maps)), (item.right, maps))
        self.assertIsNone(matching.read(matching.answer(0, None)))
        for wrong in ("", "none", "none none [END]", "open use L0 1 x0 [END]",
                      "open use L0 1 x0 , 1 x0 , 1 x0 [END]", "fill 1 x0 , 1 x0 [END]",
                      "open use_cancel L0 1 x0 , 1 x0 [END]", "use L0 1 x0 , 1 x0 [END]",
                      "open use L0 1 x0 , 1 x0", "open use L0 1 + 1 x0 , 1 x0 [END]"):
            with self.subTest(wrong), self.assertRaises(tokens.Malformed):
                matching.read(wrong.split())


class Stream(unittest.TestCase):
    def test_only_the_right_lemma_fits_and_the_axis_varies(self):
        """The last three are the first of seed 0 to draw a constant axis and be drawn again."""
        redrawn = [matching.draw(f"0:0:{number}", BANNED) for number in (100, 134, 564)]
        for item in [*drawn(), *redrawn]:
            fits = [bool(matching.fitting(form, item.axis)) for form in item.forms]
            self.assertEqual(fits, [place == item.right for place in range(3)])
            self.assertTrue(any(power for (power,) in item.axis))

    def test_the_right_lemma_is_often_a_named_one_and_stands_anywhere(self):
        *named, robinson = standing()
        rights = [made_from(item) for item in drawn()]
        self.assertTrue(all(form in rights for form in named))
        self.assertTrue(50 <= sum(form in named for form in rights) <= 100)
        self.assertEqual({item.right for item in drawn()}, {0, 1, 2})
        self.assertFalse(any(robinson in item.forms for item in drawn()))
        self.assertTrue(all(len({str(form) for form in item.forms}) == 3 for item in drawn()))

    def test_every_slice_with_a_slope_is_drawn(self):
        """Read off the axes that one slice alone fits. No named lemma has such an axis."""
        pairs = set(itertools.product(range(-2, 3), repeat=2))
        slopes, starts = set(), set()
        for number in range(600):
            item = matching.draw(f"slice:{number}", BANNED)
            if made_from(item) in standing():
                continue
            maps, *others = matching.fitting(made_from(item), item.axis)
            if not others:
                slopes.add(tuple(int(poly.get((1,), 0)) for poly in maps))
                starts.add(tuple(int(poly.get((0,), 0)) for poly in maps))
        self.assertEqual((slopes, starts), (pairs - {(0, 0)}, pairs))

    def test_a_banned_lemma_never_appears(self):
        """With one of its own lemmas banned, an item is drawn again with other lemmas."""
        shown = data.goal_key(sos.FORMS["motzkin"])
        flat = matching._affine(sos.FORMS["motzkin"])
        self.assertTrue(any(flat in item.forms for item in drawn()))
        for number in range(40):
            self.assertNotIn(flat, matching.draw(f"test:{number}", BANNED | {shown}).forms)

    def test_both_arms_show_the_same_items(self):
        """Motzkin's lemma is banned too: these few items would show none of the eight anyway."""
        ban = BANNED | {data.goal_key(sos.FORMS["motzkin"])}
        alone = matching.chunk("P", 0, 3, 20, ban)
        together = matching.chunk("C", 0, 3, 20, ban)
        self.assertEqual((len(alone), len(together)), (60, 20))
        for number, row in enumerate(together):
            item = matching.draw(f"0:3:{number}", ban)
            (start, end), = row.spans
            self.assertEqual(list(row.tokens[:start]), matching.question(item.forms, item.axis))
            slot, maps = matching.read(row.tokens[start:end])
            self.assertEqual((slot, maps),
                             (item.right, matching.label(item.forms[slot], item.axis)))
            for turn, mine in enumerate(alone[3 * number:3 * number + 3]):
                (start, end), = mine.spans
                self.assertEqual(list(mine.tokens[:start]),
                                 matching.question([item.forms[turn]], item.axis))
                said = matching.read(mine.tokens[start:end])
                self.assertEqual(said, (0, maps) if turn == item.right else None)
        self.assertEqual(together, matching.chunk("C", 0, 3, 20, ban))
        self.assertNotEqual(together, matching.chunk("C", 1, 3, 20, ban))

    def test_every_process_draws_the_same_stream(self):
        """The arms, the seeds and a resumed run each draw it in a process of their own. After any
        change to it, no run can be compared with one from before."""
        rows = [example.tokens for arm in matching.ARMS
                for example in matching.chunk(arm, 0, 0, 12, BANNED)]
        self.assertEqual(hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
                         "02bf5a9cbe5f82e7a5f61dd3db63c4cc99fcba17df5186393c6376634d3e8a70")

    def test_an_unknown_arm_is_refused(self):
        with self.assertRaises(ValueError):
            matching.examples("T", drawn()[0])


class Sets(unittest.TestCase):
    def test_a_scored_axis_is_the_goals_own_with_its_variable_renamed(self):
        for (item, library), case in zip(scored.unseen(), unseen(), strict=True):
            self.assertEqual(case.id, item.id)
            self.assertEqual({power for form in case.forms for power in form} & {()}, set())
            self.assertEqual(library.entries[2 * case.right + 1].id, item.evidence["tree"]["id"])
            self.assertEqual(case.forms[case.right], library.entries[2 * case.right + 1].target)
            self.assertTrue(matching.fitting(case.forms[case.right], case.axis))

    def test_no_training_lemma_is_in_the_unseen_set(self):
        shown = {str(sorted(form.items())) for item in drawn() for form in item.forms}
        asked = {str(sorted(form.items())) for item in unseen() for form in item.forms}
        self.assertEqual((len(asked), shown & asked), (8, set()))

    def test_a_known_items_lemmas_stand_in_an_order_drawn_from_its_id(self):
        """In arm C's three orders a pair of lemmas keeps its order twice, so a fixed first order
        would favour one lemma of the pair."""
        item = unseen()[0]
        named = [matching.Item(str(number), item.forms, item.right, item.axis)
                 for number in range(60)]
        orders = set()
        for one in named:
            other = matching.shuffled(one)
            orders.add(tuple(item.forms.index(form) for form in other.forms))
            self.assertEqual(other.forms[other.right], one.forms[one.right])
            self.assertEqual((other.id, other.axis), (one.id, one.axis))
            self.assertEqual(other, matching.shuffled(one))
        self.assertEqual(len(orders), 6)

    def test_another_axis_comes_from_another_lemma(self):
        for item, other in zip(unseen(), matching.exchanged(unseen()), strict=True):
            self.assertEqual((item.id, item.forms, item.right),
                             (other.id, other.forms, other.right))
            self.assertNotEqual(item.axis, other.axis)

    def test_the_rules_read_the_gate_and_the_unseen_set(self):
        """The registered validation set takes a minute to draw, so a small one stands in."""
        library, affine = standard(), sos.generate(0, 8, ["A.affine"])
        with mock.patch.object(scored, "validation_items",
                               return_value={"A.affine": affine}) as validation:
            sets = matching.sets()
        validation.assert_called_once_with()
        self.assertEqual(sets, {"K": [matching.shuffled(matching.case(item, library))
                                      for item in affine if scored.gated(item)], "U": unseen()})


class Scores(unittest.TestCase):
    def test_a_perfect_reader_gets_everything(self):
        for arm in matching.ARMS:
            rows = reader(arm, unseen())
            self.assertEqual(matching.slices_met(arm, unseen(), rows), 144)
            self.assertEqual(matching.lemmas_named(arm, unseen(), rows), 144)

    def test_a_fixed_slot_names_one_third(self):
        rows = reader("C", unseen())
        for slot in tokens.SLOTS[:3]:
            for row in rows:
                row["answer"] = f"open use {slot} 1 x0 , 1 x0 [END]"
            self.assertEqual(matching.lemmas_named("C", unseen(), rows), 48)
        self.assertEqual(matching.slices_met("C", unseen(), rows), 144)

    def test_a_slice_that_only_a_told_model_writes_is_a_miss_and_is_reported(self):
        sets = {"K": unseen(), "U": unseen()}
        rows = [row | {"set": label, "answer": "none [END]"}
                for label in sets for row in reader("P", unseen())]
        record = matching.marks("P", sets, rows)
        for rule in ("M1", "M2"):
            self.assertEqual((record[rule]["met"], record[rule]["met_when_told"],
                              record[rule]["passes"]), (0, 144, False))

    def test_a_reader_that_fails_on_one_lemma_shows_it_by_lemma(self):
        poor = unseen()[0].forms[unseen()[0].right]
        for arm in matching.ARMS:
            rows = reader(arm, unseen())
            wrong = {item.id for item in unseen() if item.forms[item.right] == poor}
            for row in rows:
                if row["id"] in wrong:
                    row |= {"answer": "none [END]", "given": "none [END]", "none": 0.0}
            found = matching.by_lemma(arm, unseen(), rows)
            self.assertEqual([entry["items"] for entry in found], [18] * 8)
            self.assertEqual(sorted(entry["met"] for entry in found), [0] + [18] * 7)
            by_chance = 6 if arm == "P" else 0
            self.assertEqual(sorted(entry["named"] for entry in found), [by_chance] + [18] * 7)
            self.assertAlmostEqual(sum(entry["picked"] for entry in found),
                                   144 if arm == "P" else 126, places=1)

    def test_arm_c_gets_the_mean_of_its_orders(self):
        rows = [row if row["turn"] == 0 else row | {"given": "none [END]"}
                for row in reader("C", unseen())]
        self.assertEqual(matching.slices_met("C", unseen(), rows), 48)

    def test_another_lemma_that_fits_is_rightly_named_but_its_slice_does_not_count(self):
        """(x0^2 - 1)^2 is Motzkin's lemma at (x0, 1) and Robinson's at (x0, x0). Ten of K's items
        have a second lemma like that, and none of U's."""
        item = matching.Item("both", tuple(standing()), 0,
                             {(4,): Fraction(1), (2,): Fraction(-2), (0,): Fraction(1)})
        said = "open use {} 1 x0 , 1 x0 [END]"
        for arm, rows in (
                ("P", [{"answer": said.format("L0"), "none": -turn} for turn in range(3)]),
                ("C", [{"answer": said.format(tokens.SLOTS[order.index(2)]),
                        "given": said.format(tokens.SLOTS[order.index(0)])}
                       for order in matching.orders()])):
            rows = [row | {"id": "both", "turn": turn} for turn, row in enumerate(rows)]
            self.assertEqual(matching.lemmas_named(arm, [item], rows), 1)
            self.assertEqual(matching.slices_met(arm, [item], rows), 0)

    def test_a_tie_between_all_lemmas_names_one_third(self):
        rows = [row | {"none": -1.0} for row in reader("P", unseen())]
        self.assertEqual(matching.lemmas_named("P", unseen(), rows), 48)

    def test_the_smallest_difference_is_no_tie(self):
        rows = [row | {"none": row["none"] / 1e9 - 1} for row in reader("P", unseen())]
        self.assertEqual(matching.lemmas_named("P", unseen(), rows), 144)

    def test_a_wrong_slice_a_wrong_slot_and_no_answer_score_nothing(self):
        for arm, key in (("P", "answer"), ("C", "given")):
            right = reader(arm, unseen())
            for said in ("none [END]", "open use L7 1 x0 , 1 x0 [END]", "open open", "",
                         "open use L0 0 , 0 [END]"):
                rows = [row | {key: said} for row in right]
                self.assertEqual(matching.slices_met(arm, unseen(), rows), 0, (arm, said))

    def test_an_answer_that_spells_no_shown_lemma_names_none(self):
        items = unseen()[::12]
        for said in ("none [END]", "open use L7 1 x0 , 1 x0 [END]", "open use L1 1 x0", ""):
            rows = [row | {"answer": said} for row in reader("C", items)]
            self.assertEqual(matching.lemmas_named("C", items, rows), 0, said)

    def test_answers_to_another_axis_do_not_fit_the_items_own(self):
        rows = reader("P", matching.exchanged(unseen()))
        self.assertLess(matching.slices_met("P", unseen(), rows), 5)

    def test_every_question_must_be_answered_once(self):
        rows = reader("P", unseen())
        for wrong in (rows[1:], [*rows, rows[0]], [*rows[1:], rows[0] | {"id": "other"}]):
            with self.assertRaises(ValueError):
                matching.slices_met("P", unseen(), wrong)

    def test_the_marks_are_the_plans(self):
        """Each rule at its mark, and one item below it with all else perfect, on sets of the
        registered sizes. The mark of 130.5 takes a tie. The control's rows are not read."""
        known, new = [*unseen(), matching.draw("one more", BANNED)], unseen()
        sets = {"K": known, "U": new}
        perfect = {label: reader("P", items) for label, items in sets.items()}

        def rows(k, u, named_k, named_u):
            found = []
            for label, items, right, named in (("K", known, k, named_k), ("U", new, u, named_u)):
                for at, row in enumerate(map(dict, perfect[label])):
                    place, turn = divmod(at, 3)
                    own = items[place].right == turn
                    if own and place >= right:
                        row["answer"] = "none [END]"
                    if place >= named:
                        row["none"] = 0.0 if own else -9.0
                    elif place + 1 > named and (turn - items[place].right) % 3 == 1:
                        row["none"] = -9.0
                    found += [row | {"set": label}, row | {"set": f"{label}, another axis"}]
            return matching.marks("P", sets, found)

        self.assertEqual(json.loads(json.dumps(rows(116, 87, 130.5, 130))), {
            "M1": {"met": 116, "met_when_told": 145, "of": 145, "needs": 116, "passes": True},
            "M2": {"met": 87, "met_when_told": 144, "of": 144, "needs": 87, "passes": True},
            "M3": {"named": {"K": 130.5, "U": 130}, "of": {"K": 145, "U": 144}, "needs": 0.9,
                   "passes": True},
            "passes": True})
        for given, failing in (((115, 144, 145, 144), "M1"), ((145, 86, 145, 144), "M2"),
                               ((145, 144, 130, 144), "M3"), ((145, 144, 145, 129), "M3")):
            record = rows(*given)
            self.assertFalse(record["passes"])
            self.assertEqual([name for name in ("M1", "M2", "M3") if not record[name]["passes"]],
                             [failing])


if __name__ == "__main__":
    unittest.main()
