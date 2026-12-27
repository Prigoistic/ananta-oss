"""The committed sets of SLEB v1, what the blind policy and the depth-first reader solve of them,
and the log of N's lemmas are what the code computes. Slow: it draws the registered validation set
and runs both policies again."""

import contextlib
import inspect
import io
import json
import random
import sys
import tempfile
import unittest
from fractions import Fraction
from math import inf
from pathlib import Path
from unittest import mock

from ananta.domains import sos
from ananta.domains.algebra import add, compose, linear, problem
from ananta.rls import VERSION, standing
from ananta.rls.lean import LeanUnavailable, lake_path, run_requests, tamper
from ananta.rls.ontology import Disagreement, Tampered, load
from ananta.rls.statement import digest, statement
from ananta.sleb import data, imitation, scored, tokens
from ananta.sleb.steps import Walk
from experiments.sleb_v1 import admit, freeze, verdict
from tests.experiments.registered import other_goals, validation
from tests.experiments.test_ontology import Accepting

ROOT = Path(__file__).parents[2]
RECORD = ROOT / "experiments" / "sleb_v1" / "sets.json"
SETS = json.loads(RECORD.read_text())
RUNS = RECORD.parent / "runs"
PROBE = json.loads((ROOT / "experiments" / "rls_hard" / "slice_probe.json").read_text())

LEAN = None
try:
    lake_path()
except LeanUnavailable as exc:
    LEAN = f"Lean replay skipped: {exc}"


def new_items():
    return [item for _, items in scored.draw() for item in items]


def goal(form, *rows, plus=0):
    """form(maps) for the affine maps with these coefficients, each row's constant last, and `plus`
    times the product of all the variables, which is zero wherever one of them is."""
    arity = len(rows[0]) - 1
    image = compose(form, [linear(row, arity) for row in rows], arity)
    return problem([f"x{i}" for i in range(arity)], add(image, {(1,) * arity: Fraction(plus)}))


class Sets(unittest.TestCase):
    def assertFrozen(self, name, items, size):
        found = {item.id: data.problem_key(item.problem) for item in items}
        self.assertEqual(len(set(found.values())), size)
        self.assertEqual(list(SETS[name]["items"].items()), list(found.items()))
        self.assertEqual(SETS[name]["digest"], digest(found))

    def test_k_is_the_gate_of_the_registered_validation_set(self):
        self.assertFrozen("known", [item for item, _ in scored.known(validation())], 145)

    def test_n_is_the_draw_in_force(self):
        self.assertFrozen("new", new_items(), 144)
        self.assertEqual(SETS["new"]["seed"], scored.NEW_SEED)

    def test_training_withholds_both_sets_and_no_item_of_n_is_a_goal_scored_elsewhere(self):
        known, new = (set(SETS[name]["items"].values()) for name in ("known", "new"))
        self.assertLess(known, other_goals())
        self.assertFalse(new & other_goals())
        self.assertLessEqual(known | new, scored.withheld(validation()))

    def test_one_table_can_hold_the_outcomes_of_both_sets_by_id(self):
        self.assertFalse(SETS["known"]["items"].keys() & SETS["new"]["items"].keys())

    def test_every_item_closes_in_its_library_within_the_context(self):
        """Its transcript: the goal with its library, each obligation and each earlier step."""
        cases = scored.new(admit.view())
        self.assertEqual([item for item, _ in cases], new_items())
        for item, library in [*scored.known(validation()), *cases]:
            claim = statement(item.problem)
            arity, walk, outcome = len(claim.variables), Walk(claim, library), None
            spelled = tokens.encode_problem(library, claim.target, arity)
            for filled, step in enumerate(imitation.steps(item.evidence["tree"], arity, library,
                                                          walk.order)):
                spelled += tokens.encode_obligation(walk.shown(filled), arity, visible=True)
                self.assertLessEqual(len(spelled), tokens.CONTEXT - tokens.ACTION_ROOM)
                spelled += tokens.encode_action(step, arity)
                outcome = walk.take(outcome, step)
            self.assertTrue(outcome.closed, item.id)

    def test_the_script_writes_the_committed_record(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "sets.json"
            with (mock.patch.object(scored, "validation_items", validation),
                  mock.patch.object(freeze, "judged", wraps=freeze.judged) as judged,
                  mock.patch.object(sys, "argv", ["freeze", "--out", str(out)]),
                  contextlib.redirect_stdout(io.StringIO())):
                freeze.main()
            self.assertEqual(out.read_text(), RECORD.read_text())
        self.assertEqual(judged.call_args.args, (scored.NEW_SEED, other_goals()))


class Draws(unittest.TestCase):
    def test_n_is_the_first_draw_that_passes_and_every_draw_is_on_record(self):
        draws = SETS["draws"]
        self.assertEqual([draw["seed"] for draw in draws], list(range(scored.NEW_SEED + 1)))
        self.assertEqual([freeze.passes(draw, 144) for draw in draws],
                         [False] * scored.NEW_SEED + [True])
        self.assertEqual(set(draws[-1]["lemmas"]), scored.banned())

    def test_a_draw_that_misses_a_mark_does_not_pass(self):
        """5% of 144 items is 7.2, and 90% is 129.6."""
        def draw(elsewhere=0, step=0, blind=7, reader=129.6):
            return {"scored_elsewhere": elsewhere, "one_named_step": step,
                    "blind": {"4": 99, "8": blind, "16": 99, "64": 99},
                    "depth_first_reader": {"4": 0.0, "8": reader, "16": 0.0, "64": 0.0}}

        self.assertTrue(freeze.passes(draw(), 144))
        for missed in (draw(elsewhere=1), draw(step=1), draw(blind=8), draw(reader=129.5)):
            self.assertFalse(freeze.passes(missed, 144), missed)

    def test_items_that_repeat_a_goal_or_follow_from_a_named_lemma_are_counted(self):
        """A draw of Motzkin's own items, one of them scored elsewhere."""
        items = [item for item in sos.generate(0, 24, ["A.affine"])
                 if scored.gated(item) and item.knobs["base"] == "motzkin"
                 and item.knobs["vars"] <= 3]
        with mock.patch.object(scored, "draw", lambda seed: [(sos.BASES["motzkin"], items)]):
            draw = freeze.judged(0, frozenset([data.problem_key(items[0].problem)]))
        self.assertGreater(len(items), 1)
        self.assertEqual((draw["scored_elsewhere"], draw["one_named_step"]), (1, len(items)))
        self.assertFalse(draw["accepted"])

    def test_the_depth_first_reader_of_n_has_to_choose_among_the_lemmas_of_the_library(self):
        """On x0 the goal is (x0^2 + 4 x0 + 3)^2, which Motzkin's lemma gives as Choi-Lam's does."""
        choilam = sos.FORMS["choilam"]
        item = sos.Item("A", "A.affine", {"vars": 3},
                        goal(choilam, (1, 0, 0, 2), (0, 1, 1, 1), (0, 0, 0, 1)), {}, {})
        with mock.patch.object(scored, "draw", lambda seed: [(sos.BASES["choilam"], [item])]):
            draw = freeze.judged(0, frozenset())
        told = freeze.depth_first_reader([(item, [freeze.affine(choilam)])])
        self.assertLess(draw["depth_first_reader"]["4"], told["4"])

    def test_seeds_are_drawn_in_order_until_one_passes(self):
        outcomes = [{"seed": seed, "accepted": seed == 2} for seed in range(5)]
        with mock.patch.object(freeze, "judged", lambda seed, elsewhere: outcomes[seed]):
            self.assertEqual(freeze.tried(frozenset()), outcomes[:3])


class Policies(unittest.TestCase):
    def test_both_solve_of_k_what_the_probe_s_record_says(self):
        gate = [item for item, _ in scored.known(validation())]
        forms = [sos.FORMS[name] for name in sos.TRAIN_FORMS]
        costs = [cost for group in freeze.by_size(gate) for cost in freeze.blind(group, forms)]
        self.assertEqual({budget: sum(cost <= int(budget) for cost in costs)
                          for budget in PROBE["blind_upper_bound"]}, PROBE["blind_upper_bound"])
        for policy, probed in (("blind", PROBE["blind_upper_bound"]),
                               ("depth_first_reader", PROBE["reader"]["solved"])):
            for budget, solved in SETS["known"][policy].items():
                self.assertEqual(solved, probed[budget])

    def test_the_blind_policy_never_plays_a_slice_that_the_generator_does_not_draw(self):
        motzkin = sos.FORMS["motzkin"]
        item = sos.Item("A", "A.affine", {"vars": 2},
                        goal(motzkin, (3, 0, 1), (0, 1, 1), (0, 0, 1)), {}, {})
        self.assertEqual(freeze.blind([item], [motzkin]), [inf])

    def test_the_depth_first_reader_spends_one_check_a_variable_where_one_map_fits(self):
        """u^4 v^2 + 2 u^3 w^3 + 7 w^6 changes with the sign of u and not with v's."""
        form = {(4, 2, 0): Fraction(1), (3, 0, 3): Fraction(2), (0, 0, 6): Fraction(7)}
        for rows in (((-1, 2, 1), (2, -1, 1), (0, 0, 1)),
                     ((-1, 2, 0, 1), (2, 0, -1, 1), (0, 0, 0, 1))):
            slices = freeze.shown(statement(goal(form, *rows)))
            self.assertEqual(freeze.checks(*slices, [freeze.affine(form)], random.Random(0)),
                             len(rows[0]) - 1)


class Apart(unittest.TestCase):
    """The search that says no named lemma proves an item of N, on goals that one does prove."""

    def test_no_item_of_n_follows_from_a_named_lemma(self):
        for item in new_items():
            self.assertFalse(freeze.follows(item.problem), item.id)

    def test_every_item_that_applies_a_named_lemma_at_height_two_or_below_follows(self):
        items = [item for item, _ in scored.known(validation())]
        items += [item for item in sos.generate(0, 24, ["A.proj"]) if item.knobs["height"] <= 2]
        self.assertGreater(len(items), 160)
        for item in items:
            self.assertTrue(freeze.follows(item.problem), item.id)

    def test_what_a_multiplied_lemma_states_follows(self):
        for name in sos.TRAIN_FORMS:
            form = statement(sos.BASES[name].multiplied.statement).target
            self.assertTrue(freeze.follows(goal(form, (1, 2, 0), (0, -1, 2), (1, 0, 1))))

    def test_a_goal_follows_through_maps_that_are_constant(self):
        choilam = sos.FORMS["choilam"]
        self.assertTrue(freeze.follows(goal(choilam, (1, 2, -1), (0, 0, 0), (0, 0, 1))))
        self.assertTrue(freeze.follows(goal(choilam, (0, 0, 2), (0, 2, 1), (0, 0, 1))))

    def test_a_goal_that_agrees_with_a_lemma_only_where_a_variable_is_zero_does_not_follow(self):
        for rows in (((1, 0, 1), (0, 1, 1), (0, 0, 1)),
                     ((1, 0, 1, 0), (0, 1, 0, 1), (0, 0, 0, 1))):
            self.assertTrue(freeze.follows(goal(sos.FORMS["motzkin"], *rows)))
            self.assertFalse(freeze.follows(goal(sos.FORMS["motzkin"], *rows, plus=1)))

    def test_a_goal_that_needs_another_lemma_or_a_larger_map_does_not_follow(self):
        motzkin, robinson = sos.FORMS["motzkin"], sos.FORMS["robinson"]
        self.assertFalse(freeze.follows(goal(motzkin, (3, 0, 1), (0, 1, 1), (0, 0, 1))))
        self.assertFalse(freeze.follows(goal(robinson, (1, 0, 1), (0, 1, 2), (0, 0, 1))))


class Log(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name) / "log.jsonl"

    def printed(self, verdict):
        """What the script prints when Lean's verdict on a lemma's statement is `verdict` of it."""
        class Lean(Accepting):
            def __call__(self, request):
                return verdict(request["problem"])

        with (mock.patch.object(admit, "LeanReplay", Lean),
              mock.patch.object(sys, "argv", ["admit", "--out", str(self.out)]),
              contextlib.redirect_stderr(io.StringIO()),
              contextlib.redirect_stdout(io.StringIO()) as printed):
            admit.main()
        return printed.getvalue()

    def test_admission_writes_the_committed_bytes_and_prints_the_anchor(self):
        replayed = []
        self.assertEqual(self.printed(lambda lemma: replayed.append(lemma) or True),
                         f"{admit.ANCHOR}\n")
        self.assertEqual(self.out.read_bytes(), admit.LOG.read_bytes())
        self.assertEqual(replayed, [lemma["statement"] for lemma in admit.view().lemmas()])

    def test_a_new_lemma_that_lean_rejects_stops_the_admission(self):
        last = admit.view().lemmas()[-1]["statement"]
        with self.assertRaises(Disagreement):
            self.printed(lambda lemma: lemma != last)

    def test_a_log_that_exists_is_left_as_it_is(self):
        self.out.touch()
        with self.assertRaises(SystemExit):
            self.printed(lambda lemma: True)
        self.assertEqual(self.out.read_bytes(), b"")

    def test_an_altered_log_is_refused(self):
        self.out.write_bytes(b"".join(admit.LOG.read_bytes().splitlines(keepends=True)[:-1]))
        with mock.patch.object(admit, "LOG", self.out), self.assertRaises(Tampered):
            inspect.unwrap(admit.view)()

    def test_it_is_the_standing_ontology_with_both_forms_of_eight_lemmas_added(self):
        self.assertTrue(admit.LOG.read_bytes().startswith(standing.LOG.read_bytes()))
        self.assertEqual([record.id for record in load(admit.LOG, standing.ANCHOR).records()],
                         [record.id for record in standing.view().records()])
        added = [lemma["id"] for lemma in admit.view().lemmas()[6:]]
        self.assertEqual(added, [lemma.id for base, _ in scored.draw()
                                 for lemma in (base.multiplied, base.affine)])

    def test_no_module_of_the_package_opens_it_or_imports_what_does(self):
        for path in (ROOT / "src").rglob("*.py"):
            self.assertNotIn(admit.LOG.name, path.read_text(), path)
            self.assertNotIn("experiments.sleb_v1", path.read_text(), path)

    @unittest.skipIf(LEAN, LEAN)
    def test_lean_proves_every_new_lemma_and_no_tampered_one(self):
        lemmas = admit.view().lemmas()
        honest = {f"lemma{place}": {"version": VERSION, "problem": lemma["statement"],
                                    "evidence": {"kind": "proof", "lemmas": lemmas[:place],
                                                 "tree": lemma["proof"]}}
                  for place, lemma in enumerate(lemmas) if place >= 6}
        changed = {f"{label}_tampered": tamper(request) for label, request in honest.items()}
        verdicts = run_requests({**honest, **changed}, jobs=1)
        self.assertEqual({label for label, v in verdicts.items() if v.accepted}, set(honest))



class Verdict(unittest.TestCase):
    """The verdict of runs that solve the first items of K and N by their labels."""

    def verdict(self, solved, forge=lambda rows: None, **changed):
        """The record for runs that solve so many items of each set, once `forge` has changed their
        rows. The rows of the curve and of the controls solve nothing. `changed` gives a run other
        fields in its result.json, or None for a run without a folder."""
        cases = {"K": [item for item, _ in scored.known(validation())], "N": new_items()}
        with tempfile.TemporaryDirectory() as folder:
            for run, counts in solved.items():
                rows = [{"final": True, "set": name, "id": item.id,
                         "proof": item.evidence["tree"] if place < counts[name] else None}
                        for name, items in cases.items() for place, item in enumerate(items)]
                rows += [{**row, "proof": None, **unread} for row in rows for unread in (
                    {"final": False}, {"set": f"{row['set']}, wrong obligations"})]
                forge(rows)
                result = {"settings": {"arm": run[0], "seed": int(run[1]), "tokens": 30_000_000,
                                       "clip": 1.0},
                          "ontology": standing.ANCHOR, "new_lemmas": admit.ANCHOR}
                other = changed.get(run, {})
                if other is None:
                    continue
                result["settings"] |= other.pop("settings", {})
                (Path(folder) / run).mkdir()
                (Path(folder) / run / "result.json").write_text(json.dumps(result | other))
                (Path(folder) / run / "searches.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows))
            out = Path(folder) / "verdict.json"
            with (mock.patch.object(sys, "argv", ["verdict", "--runs", folder, "--out", str(out)]),
                  mock.patch.object(scored, "validation_items", validation),
                  contextlib.redirect_stdout(io.StringIO())):
                verdict.main()
            return json.loads(out.read_text())

    def test_it_counts_the_final_proofs_of_each_set_and_leaves_the_third_rule_unread(self):
        record = self.verdict({"T0": {"K": 73, "N": 35}, "H0": {"K": 1, "N": 1}})
        self.assertEqual((record["G1"]["solved"], record["G1"]["passes"]), (73, True))
        self.assertEqual((record["G2"]["solved"], record["G2"]["passes"]), (35, False))
        self.assertIsNone(record["G3"])

    def test_a_solve_that_holds_another_items_proof_stops_the_verdict(self):
        def exchange(rows):
            rows[0]["proof"], rows[1]["proof"] = rows[1]["proof"], rows[0]["proof"]

        with self.assertRaisesRegex(ValueError, "the kernel refuses the proof"):
            self.verdict({"T0": {"K": 2, "N": 0}, "H0": {"K": 0, "N": 0}}, exchange)

    def test_three_seeds_of_both_arms_are_compared_seed_by_seed(self):
        runs = {f"T{seed}": {"K": 80, "N": 40 + seed} for seed in range(3)}
        runs |= {f"H{seed}": {"K": 60, "N": 40} for seed in range(3)}
        rule = self.verdict(runs)["G3"]
        self.assertEqual((rule["more_solved_by_seed"], rule["passes"]), ([20, 21, 22], True))

    def test_a_run_that_is_not_the_one_its_folder_names_is_refused(self):
        runs = {"T0": {"K": 80, "N": 40}, "H0": {"K": 1, "N": 1}}
        for other in ({"settings": {"arm": "H"}}, {"settings": {"seed": 5}},
                      {"settings": {"tokens": 2_000_000}}, {"ontology": admit.ANCHOR},
                      {"new_lemmas": standing.ANCHOR}):
            with self.subTest(other), self.assertRaisesRegex(ValueError, "the rules read"):
                self.verdict(runs, T0=other)
        with self.assertRaisesRegex(ValueError, "same settings"):
            self.verdict(runs, H0={"settings": {"clip": 2.0}})

    def test_a_missing_run_is_named_and_not_read_as_a_rule_left_unread(self):
        runs = {f"{arm}{seed}": {"K": 80, "N": 40} for arm in "TH" for seed in range(3)}
        for missing in runs:
            with self.subTest(missing), self.assertRaisesRegex(FileNotFoundError, missing):
                self.verdict(runs, **{missing: None})


class Registered(unittest.TestCase):
    """The runs of seed 0, as they were recorded."""

    def test_the_committed_verdict_is_the_one_the_searches_give(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "verdict.json"
            with (mock.patch.object(sys, "argv", ["verdict", "--runs", str(RUNS), "--out",
                                                  str(out)]),
                  mock.patch.object(scored, "validation_items", validation),
                  contextlib.redirect_stdout(io.StringIO())):
                verdict.main()
            self.assertEqual(out.read_text(), (RUNS.parent / "verdict.json").read_text())

    def test_the_kernel_proves_every_solve_that_a_record_counts(self):
        cases = {"K": scored.known(validation()), "N": scored.new(admit.view())}
        controls = {"T": {"K, wrong obligations", "N, wrong obligations", "N, lemma removed"}}
        for arm in data.ARMS:
            folder = RUNS / f"{arm}0"
            verdict.settings(folder, arm, 0)
            record = json.loads((folder / "result.json").read_text())
            rows = [json.loads(line) for line in (folder / "searches.jsonl").read_text().split("\n")
                    if line]
            self.assertEqual(record["final"].keys(), cases.keys() | controls.get(arm, set()))
            for name, solved in verdict.solved(folder, cases).items():
                self.assertEqual(record["final"][name],
                                 {"solved": sum(solved.values()), "of": len(cases[name])})
            for name in controls.get(arm, ()):
                proofs = [row["proof"] for row in rows if row["final"] and row["set"] == name]
                self.assertEqual(proofs, [None] * record["final"][name]["of"])
            first = {item.id: case for case in cases["K"][:48] for item in case[:1]}
            for check in record["validations"]:
                proofs = {row["id"]: row["proof"] for row in rows
                          if not row["final"] and row["trained_tokens"] == check["tokens"]}
                solved = scored.solved(list(first.values()), proofs)
                self.assertEqual(check["known"], {"solved": sum(solved.values()), "of": 48})


if __name__ == "__main__":
    unittest.main()
