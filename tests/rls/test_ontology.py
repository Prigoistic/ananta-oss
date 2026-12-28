"""The verified library: admission, staleness, ablation, freezing and persistence."""

import dataclasses
import hashlib
import json
import random
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from unittest import mock

from ananta.rls import VERSION, check_proof, lemma_id
from ananta.rls.lean import LeanUnavailable, lake_path, tamper
from ananta.rls.ontology import (
    POLICY,
    Contradiction,
    Disagreement,
    LeanReplay,
    Policy,
    Refused,
    Source,
    Status,
    Store,
    Tampered,
    load,
)
from ananta.rls.rules import APPLY_LEMMA, APPLY_MULTIPLIED_LEMMA

SEEDS = range(25)
LIBRARY_SIZE = 12


@dataclass
class Replay:
    accept: bool = True
    version: str = "test-replay"
    calls: list = field(default_factory=list)

    def __call__(self, request):
        self.calls.append(request)
        return self.accept


def problem(terms):
    return {"kind": "forall_real_nonnegative", "variables": ["a", "b"], "terms": terms}


def sq(factor):
    return {"rule": "sq", "factor": factor}


def linear(p, q):
    return [term for term in ([[1, 0], [p, 1]], [[0, 1], [q, 1]]) if term[1][0]]


AMGM = problem([[[2, 0], [1, 1]], [[1, 1], [-2, 1]], [[0, 2], [1, 1]]])
AMGM_TREE = sq(linear(1, -1))
NEGATIVE = problem([[[1, 0], [1, 1]]])
WITNESS = {"a": [-1, 1], "b": [0, 1]}
CONFLICTS = ((Status.REFUTED, NEGATIVE, Status.THEOREM), (Status.THEOREM, AMGM, Status.REFUTED))


def credulous(request):
    """An unsound kernel: every proof proves and every point refutes."""
    verdict = "PROVED" if request["evidence"]["kind"] == "proof" else "REFUTED"
    return {"version": VERSION, "verdict": verdict, "status": "CHECKED", "rule": "credulous",
            "dependencies": []}


def unsound():
    return mock.patch("ananta.rls.ontology.check_request", credulous)


def decide(store, status, statement):
    if status is Status.THEOREM:
        return store.prove(statement, AMGM_TREE, source=Source.MODEL, round=0)
    return store.refute(statement, WITNESS, source=Source.MODEL, round=0)


def chained(lines):
    """Recompute every line's head, as a forger who knows the log format would."""
    head, forged = hashlib.sha256(b"").hexdigest(), []
    for line in lines:
        stored = json.loads(line)
        head = hashlib.sha256((head + stored["id"]).encode()).hexdigest()
        forged.append(json.dumps(dict(stored, head=head)))
    return forged


def conclusion(tree, bundle):
    result = check_proof(problem([]), tree, bundle)
    return [[powers, [-num, den]] for powers, (num, den) in result.get("residual", [])]


@dataclass
class Library:
    """A random DAG of AM-GM-style lemmas and its expected dependency closure."""

    goals: list
    trees: list
    closure: list


def random_library(rng, size=LIBRARY_SIZE):
    library, bundle, seen = Library([], [], []), [], set()

    def coefficient():
        return rng.choice([-3, -2, -1, 1, 2, 3])

    while len(library.goals) < size:
        parents = rng.sample(range(len(library.goals)), min(len(library.goals), rng.randint(0, 2)))
        parts = [{"rule": "lemma", "id": lemma_id(library.goals[p]),
                  "map": {"a": linear(coefficient(), coefficient()),
                          "b": linear(coefficient(), coefficient())}} for p in parents]
        if not parts or rng.random() < 0.3:
            parts.append(sq(linear(coefficient(), coefficient())))
        tree = {"rule": "add", "of": parts}
        goal = problem(conclusion(tree, bundle))
        if lemma_id(goal) in seen:
            continue
        seen.add(lemma_id(goal))
        library.goals.append(goal)
        library.trees.append(tree)
        library.closure.append(set(parents).union(*(library.closure[p] for p in parents)))
        bundle.append({"id": lemma_id(goal), "statement": goal, "proof": tree})
    return library


def admit(store, library, round=0):
    return [store.prove(goal, tree, source=Source.GENERATOR, round=round).id
            for goal, tree in zip(library.goals, library.trees, strict=True)]


def dependents(library, seeds):
    return {i for i, closure in enumerate(library.closure) if i in seeds or closure & seeds}


class UsePolicy(unittest.TestCase):
    def test_only_axioms_and_theorems_discharge(self):
        self.assertEqual({s for s, p in POLICY.items() if p.discharges},
                         {Status.AXIOM, Status.THEOREM})

    def test_stale_is_unusable(self):
        self.assertEqual(POLICY[Status.STALE],
                         Policy(discharges=False, label=None, action=False, prior=False))
        self.assertEqual(POLICY[Status.THEOREM].label, "positive")
        self.assertEqual(POLICY[Status.REFUTED].label, "negative")


class Admission(unittest.TestCase):
    def test_theorem_needs_kernel_and_replay(self):
        replay = Replay()
        store = Store(replay=replay)
        record = store.prove(AMGM, AMGM_TREE, source=Source.MODEL, round=3)
        self.assertEqual(store.view().status(record.id), Status.THEOREM)
        self.assertEqual(record.provenance.checkers, {"rls": VERSION, "replay": "test-replay"})
        self.assertEqual(record.provenance.source, Source.MODEL)
        self.assertEqual(len(replay.calls), 1)
        self.assertEqual(replay.calls[0]["problem"], AMGM)

    def test_kernel_rejection_is_refused_without_replay(self):
        replay = Replay()
        store = Store(replay=replay)
        with self.assertRaises(Refused) as caught:
            store.prove(AMGM, sq(linear(1, 1)), source=Source.MODEL, round=0)
        self.assertIn("proof.identity_mismatch", str(caught.exception))
        self.assertEqual(replay.calls, [])
        self.assertEqual(store.view().records(), [])

    def test_disagreement_records_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "library.jsonl"
            store = Store(path, replay=Replay(accept=False))
            with self.assertRaises(Disagreement):
                store.prove(AMGM, AMGM_TREE, source=Source.MODEL, round=0)
            self.assertEqual(store.view().records(), [])
            self.assertEqual(store.view().lemmas(), [])
            self.assertFalse(path.exists() and path.read_text())

    def test_deciding_a_statement_both_ways_is_an_alarm(self):
        for genuine, statement, forged in CONFLICTS:
            with self.subTest(forged.value), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "library.jsonl"
                with unsound():
                    forgery = decide(Store(replay=Replay()), forged, statement)
                store = Store(path, replay=Replay())
                first = decide(store, genuine, statement)
                log = path.read_text()
                with unsound(), self.assertRaises(Contradiction) as caught:
                    decide(store, forged, statement)
                for text in (first.id, forgery.id, "unsound"):
                    self.assertIn(text, str(caught.exception))
                self.assertEqual(store.view().records(), [first])
                self.assertEqual(path.read_text(), log)

    def test_conflict_with_a_stale_record_is_not_an_alarm(self):
        for genuine, statement, forged in CONFLICTS:
            store = Store(replay=Replay())
            store.invalidate(decide(store, genuine, statement).id, "checker upgraded")
            with unsound():
                record = decide(store, forged, statement)
            self.assertEqual(store.view().status(record.id), forged)

    def test_duplicate_theorem_is_refused(self):
        store = Store(replay=Replay())
        store.prove(AMGM, AMGM_TREE, source=Source.MODEL, round=0)
        with self.assertRaises(Refused):
            store.prove(AMGM, {"rule": "scale", "weight": [1, 1], "of": AMGM_TREE},
                        source=Source.MODEL, round=0)

    def test_model_never_writes_an_axiom(self):
        store = Store(replay=Replay())
        for source in (Source.MODEL, Source.GENERATOR, Source.KERNEL):
            with self.assertRaises(Refused):
                store.add(Status.AXIOM, {"rule": "sq"}, {}, source=source, round=0)
        axiom = store.add(Status.AXIOM, {"rule": "sq"}, {}, source=Source.HUMAN, round=0)
        self.assertEqual(store.view().status(axiom.id), Status.AXIOM)

    def test_checked_statuses_need_their_checkers(self):
        store = Store(replay=Replay())
        for status in (Status.THEOREM, Status.REFUTED, Status.STALE):
            with self.assertRaises(Refused):
                store.add(status, AMGM, {}, source=Source.HUMAN, round=0)

    def test_refutation_needs_a_checked_counterexample(self):
        store = Store(replay=Replay())
        record = store.refute(NEGATIVE, WITNESS, source=Source.MODEL, round=0)
        self.assertEqual(store.view().status(record.id), Status.REFUTED)
        with self.assertRaises(Refused):
            store.refute(NEGATIVE, {"a": [1, 1], "b": [0, 1]}, source=Source.MODEL, round=0)
        with self.assertRaises(Refused):
            store.refute(AMGM, {"a": [1, 1], "b": [5, 1]}, source=Source.MODEL, round=0)

    def test_dependencies_must_discharge(self):
        store = Store(replay=Replay())
        guess = store.add(Status.CONJECTURE, AMGM, {"note": "model"}, source=Source.MODEL,
                          round=0)
        axiom = store.add(Status.AXIOM, {"rule": "sq"}, {}, source=Source.HUMAN, round=0)
        with self.assertRaises(Refused):
            store.add(Status.HEURISTIC, {"try": "sq"}, {}, source=Source.MODEL, round=0,
                      dependencies=[guess.id])
        with self.assertRaises(Refused):
            store.add(Status.HEURISTIC, {"try": "sq"}, {}, source=Source.MODEL, round=0,
                      dependencies=["0" * 64])
        hint = store.add(Status.HEURISTIC, {"try": "sq"}, {}, source=Source.MODEL, round=0,
                         dependencies=[axiom.id])
        self.assertEqual(hint.dependencies, (axiom.id,))
        store.invalidate(axiom.id, "rule changed")
        with self.assertRaises(Refused):
            store.add(Status.OBSERVATION, {"try": "sq"}, {}, source=Source.MODEL, round=0,
                      dependencies=[axiom.id])

    def test_identical_record_is_refused(self):
        store = Store(replay=Replay())
        store.add(Status.CONJECTURE, AMGM, {}, source=Source.MODEL, round=0)
        with self.assertRaises(Refused):
            store.add(Status.CONJECTURE, AMGM, {}, source=Source.MODEL, round=0)

    def test_an_invalidation_needs_an_entry_of_the_log_and_a_reason(self):
        store = Store(replay=Replay())
        guess = store.add(Status.CONJECTURE, AMGM, {}, source=Source.MODEL, round=0)
        for target, reason in (("0" * 64, "no such entry"), (guess.id, None)):
            with self.subTest(reason), self.assertRaises(ValueError):
                store.invalidate(target, reason)


class RuleEntries(unittest.TestCase):
    def test_a_declared_rule_is_read_by_name_and_changes_the_snapshot(self):
        store = Store(replay=Replay())
        before = store.freeze()
        store.declare(APPLY_LEMMA)
        self.assertEqual(store.view().rule("apply_lemma"), APPLY_LEMMA)
        self.assertEqual(store.view().rules(), [APPLY_LEMMA])
        self.assertEqual(store.at(before).rules(), [])
        with self.assertRaises(KeyError):
            store.at(before).rule("apply_lemma")

    def test_rules_are_listed_in_log_order(self):
        store = Store(replay=Replay())
        for rule in (APPLY_MULTIPLIED_LEMMA, APPLY_LEMMA):
            store.declare(rule)
        self.assertEqual(store.view().rules(), [APPLY_MULTIPLIED_LEMMA, APPLY_LEMMA])

    def test_a_rule_discharges_nothing(self):
        store = Store(replay=Replay())
        store.declare(APPLY_LEMMA)
        self.assertNotIn(APPLY_LEMMA.id, store.view())
        self.assertEqual(store.view().lemmas(), [])
        with self.assertRaises(Refused):
            store.add(Status.HEURISTIC, {"try": "sq"}, {}, source=Source.MODEL, round=0,
                      dependencies=[APPLY_LEMMA.id])

    def test_one_version_of_a_rule_is_active_at_a_time(self):
        store = Store(replay=Replay())
        store.declare(APPLY_LEMMA)
        second = dataclasses.replace(APPLY_LEMMA, version=2)
        for rule in (APPLY_LEMMA, second):
            with self.assertRaises(Refused):
                store.declare(rule)
        store.invalidate(APPLY_LEMMA.id, "a proof was pruned")
        self.assertEqual(store.view().rules(), [])
        with self.assertRaises(KeyError):
            store.view().rule("apply_lemma")
        with self.assertRaises(Refused):
            store.declare(APPLY_LEMMA)
        store.declare(second)
        self.assertEqual(store.view().rules(), [second])

    def test_ablation_hides_a_rule_and_keeps_the_lemmas(self):
        store = Store(replay=Replay())
        store.declare(APPLY_LEMMA)
        record = store.prove(AMGM, AMGM_TREE, source=Source.MODEL, round=0)
        view = store.view().without([APPLY_LEMMA.id])
        self.assertEqual((view.rules(), view.records()), ([], [record]))
        with self.assertRaises(KeyError):
            view.rule("apply_lemma")
        self.assertEqual(view.without([record.id]).rules(), [])
        self.assertEqual(store.view().without([record.id]).rules(), [APPLY_LEMMA])


class RandomLibraries(unittest.TestCase):
    def test_dependencies_are_the_transitive_closure(self):
        for seed in SEEDS:
            library = random_library(random.Random(seed))
            store = Store(replay=Replay())
            ids = admit(store, library)
            view = store.view()
            for index, identifier in enumerate(ids):
                expected = sorted(ids[p] for p in library.closure[index])
                self.assertEqual(list(view.get(identifier).dependencies), expected, seed)

    def test_export_is_in_dependency_order_and_checks(self):
        for seed in SEEDS:
            library = random_library(random.Random(seed))
            store = Store(replay=Replay())
            admit(store, library)
            lemmas = store.view().lemmas()
            self.assertEqual([lemma["id"] for lemma in lemmas],
                             [lemma_id(goal) for goal in library.goals])
            last = {"rule": "lemma", "id": lemmas[-1]["id"],
                    "map": {"a": [[[1, 0], [1, 1]]], "b": [[[0, 1], [1, 1]]]}}
            self.assertEqual(check_proof(library.goals[-1], last, lemmas)["verdict"],
                             "PROVED", seed)

    def test_invalidation_propagates_to_dependents(self):
        for seed in SEEDS:
            rng = random.Random(seed)
            library = random_library(rng)
            store = Store(replay=Replay())
            ids = admit(store, library)
            target = rng.randrange(len(ids))
            store.invalidate(ids[target], "premise changed")
            stale = dependents(library, {target})
            view = store.view()
            for index, identifier in enumerate(ids):
                expected = Status.STALE if index in stale else Status.THEOREM
                self.assertEqual(view.status(identifier), expected, (seed, index))
            exported = [lemma["id"] for lemma in view.lemmas()]
            self.assertEqual(exported, [lemma_id(g) for i, g in enumerate(library.goals)
                                        if i not in stale])
            citation = {"rule": "lemma", "id": lemma_id(library.goals[target]),
                        "map": {"a": linear(1, 0), "b": linear(0, 1)}}
            with self.assertRaises(Refused) as caught:
                store.prove(library.goals[target], citation, source=Source.MODEL, round=1)
            self.assertIn("proof.unknown_lemma", str(caught.exception))

    def test_reproof_after_invalidation_is_admitted(self):
        store = Store(replay=Replay())
        first = store.prove(AMGM, AMGM_TREE, source=Source.MODEL, round=0)
        store.invalidate(first.id, "checker upgraded")
        again = store.prove(AMGM, AMGM_TREE, source=Source.MODEL, round=1)
        self.assertNotEqual(first.id, again.id)
        self.assertEqual(store.view().status(again.id), Status.THEOREM)
        self.assertEqual([lemma["id"] for lemma in store.view().lemmas()], [lemma_id(AMGM)])

    def test_without_hides_dependents(self):
        for seed in SEEDS:
            rng = random.Random(seed)
            library = random_library(rng)
            store = Store(replay=Replay())
            ids = admit(store, library)
            removed = set(rng.sample(range(len(ids)), 2))
            view = store.view().without(ids[i] for i in removed)
            hidden = dependents(library, removed)
            self.assertEqual({r.id for r in view.records()},
                             {ids[i] for i in range(len(ids)) if i not in hidden}, seed)
            self.assertEqual([lemma["id"] for lemma in view.lemmas()],
                             [lemma_id(g) for i, g in enumerate(library.goals)
                              if i not in hidden])
            for index in hidden:
                self.assertNotIn(ids[index], view)
            self.assertEqual(len(store.view().records()), len(ids))

    def test_ablating_an_unknown_id_is_an_error(self):
        """A statement id or a rule's name is a likely slip, and hides nothing."""
        store = Store(replay=Replay())
        store.declare(APPLY_LEMMA)
        record = store.prove(AMGM, AMGM_TREE, source=Source.MODEL, round=0)
        for slip in (lemma_id(AMGM), APPLY_LEMMA.name):
            with self.subTest(slip), self.assertRaises(KeyError):
                store.view().without([slip])
        view = store.view().without([record.id])
        self.assertEqual(view.without([record.id]).records(), [])

    def test_an_edit_to_an_exported_lemma_does_not_reach_the_view(self):
        store = Store(replay=Replay())
        store.prove(AMGM, AMGM_TREE, source=Source.MODEL, round=0)
        view = store.view()
        view.lemmas()[0]["statement"]["terms"].clear()
        self.assertEqual([lemma["id"] for lemma in view.lemmas()], [lemma_id(AMGM)])

    def test_frozen_snapshot_ignores_later_records(self):
        for seed in SEEDS:
            rng = random.Random(seed)
            library = random_library(rng)
            store = Store(replay=Replay())
            ids = admit(store, library)
            snapshot = store.freeze()
            extra = store.add(Status.CONJECTURE, {"guess": seed}, {}, source=Source.MODEL,
                              round=1)
            store.invalidate(ids[rng.randrange(len(ids))], "later round")
            frozen = store.at(snapshot)
            self.assertNotIn(extra.id, frozen)
            self.assertTrue(all(frozen.status(i) is Status.THEOREM for i in ids))
            self.assertEqual(store.at(snapshot).lemmas(), frozen.lemmas())
            self.assertNotEqual(store.freeze(), snapshot)
            with self.assertRaises(KeyError):
                store.at("f" * 64)


class Persistence(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "library.jsonl"

    def populated(self, seed=7):
        rng = random.Random(seed)
        library = random_library(rng)
        store = Store(self.path, replay=Replay())
        ids = admit(store, library)
        store.add(Status.OBSERVATION, {"numeric": "min 0.25"}, {"samples": 100},
                  source=Source.GENERATOR, round=0, dependencies=[ids[0]])
        store.refute(NEGATIVE, WITNESS, source=Source.MODEL, round=0)
        store.invalidate(ids[rng.randrange(len(ids))], "premise changed")
        return store

    def lines(self):
        return self.path.read_text().splitlines()

    def write(self, lines):
        self.path.write_text("".join(line + "\n" for line in lines))

    def test_reload_reproduces_ids_statuses_and_snapshot(self):
        store = self.populated()
        loaded = Store(self.path, replay=Replay(accept=False))
        before, after = store.view(), loaded.view()
        self.assertEqual([r.id for r in before.records()], [r.id for r in after.records()])
        self.assertEqual([before.status(r.id) for r in before.records()],
                         [after.status(r.id) for r in after.records()])
        self.assertEqual(before.lemmas(), after.lemmas())
        self.assertEqual(store.freeze(), loaded.freeze())

    def test_a_rule_survives_a_reload_and_a_forged_one_does_not(self):
        rule = dataclasses.replace(APPLY_LEMMA, version=2)
        Store(self.path, replay=Replay()).declare(rule)
        self.assertEqual(Store(self.path, replay=Replay()).view().rules(), [rule])
        genuine = json.loads(self.lines()[0])["entry"]
        for key, value in {"source": "model", "conclusion": "guess", "version": True,
                           "obligations": 5, "soundness": None, "extra": 1}.items():
            entry = genuine | {key: value}
            canonical = json.dumps(entry, sort_keys=True, separators=(",", ":"))
            for identifier in (hashlib.sha256(canonical.encode()).hexdigest(), rule.id):
                self.write(chained([json.dumps({"id": identifier, "entry": entry})]))
                with self.subTest(key, id=identifier), self.assertRaises(Tampered):
                    Store(self.path, replay=Replay())

    def test_a_line_that_cannot_be_read_is_tampering_and_names_the_line(self):
        store = Store(self.path, replay=Replay())
        store.add(Status.CONJECTURE, AMGM, {}, source=Source.MODEL, round=0)
        (first,) = self.lines()
        entry = json.loads(first)["entry"]
        odd = {f"dependencies {value}": json.dumps(
                   {"id": "0" * 64, "entry": entry | {"dependencies": value}, "head": "0" * 64})
               .encode() for value in ([1, "a"], [{}], [[]], [None])}
        for name, line in {**odd, "not UTF-8": b'{"id": "\xff"}', "too deep": b"[" * 200_000,
                           "cut short": first.encode()[:-5]}.items():
            self.path.write_bytes(first.encode() + b"\n" + line + b"\n")
            with self.subTest(name), self.assertRaisesRegex(Tampered, "^line 2 of "):
                Store(self.path, replay=Replay())

    def test_an_entry_of_an_unknown_type_is_rejected(self):
        store = Store(self.path, replay=Replay())
        store.add(Status.CONJECTURE, AMGM, {}, source=Source.MODEL, round=0)
        entry = json.loads(self.lines()[0])["entry"] | {"type": "rul"}
        canonical = json.dumps(entry, sort_keys=True, separators=(",", ":"))
        self.write(chained([json.dumps({"id": hashlib.sha256(canonical.encode()).hexdigest(),
                                        "entry": entry})]))
        with self.assertRaises(Tampered):
            Store(self.path, replay=Replay())

    def test_load_reads_a_log_up_to_its_anchor_and_refuses_any_other(self):
        store = self.populated()
        anchor, records = store.freeze(), store.view().records()
        store.add(Status.CONJECTURE, {"later": "round"}, {}, source=Source.MODEL, round=1)
        self.assertEqual(load(self.path, anchor).records(), records)
        with self.assertRaises(Tampered):
            load(self.path, "f" * 64)

    def test_edited_line_is_rejected(self):
        self.populated()
        lines = self.lines()
        for index, edit in ((0, ("provenance", "round", 9)), (-1, (None, "reason", "edited"))):
            entry = json.loads(lines[index])
            outer, key, value = edit
            (entry["entry"][outer] if outer else entry["entry"])[key] = value
            edited = list(lines)
            edited[index] = json.dumps(entry)
            self.write(edited)
            with self.assertRaises(Tampered) as caught:
                Store(self.path, replay=Replay())
            self.assertIn("id does not match", str(caught.exception))

    def test_forged_theorem_with_matching_id_is_rejected(self):
        store = Store(self.path, replay=Replay())
        store.add(Status.CONJECTURE, NEGATIVE, {"kind": "proof", "tree": AMGM_TREE},
                  source=Source.MODEL, round=0)
        entry = dict(json.loads(self.lines()[0])["entry"], status="THEOREM")
        canonical = json.dumps(entry, sort_keys=True, separators=(",", ":"))
        self.write(chained([json.dumps({"id": hashlib.sha256(canonical.encode()).hexdigest(),
                                        "entry": entry})]))
        with self.assertRaises(Tampered) as caught:
            Store(self.path, replay=Replay())
        self.assertIn("line 1", str(caught.exception))
        self.assertIn("kernel did not prove", str(caught.exception))

    def test_moved_dropped_or_inserted_line_is_rejected(self):
        self.populated()
        lines = self.lines()
        other = Store(self.path.with_name("other.jsonl"), replay=Replay())
        other.add(Status.CONJECTURE, {"foreign": True}, {}, source=Source.MODEL, round=0)
        foreign = other.path.read_text().splitlines()[0]
        observation = LIBRARY_SIZE
        edits = {"swap": [*lines[:observation], lines[observation + 1], lines[observation],
                          *lines[observation + 2:]],
                 "drop": [*lines[:observation], *lines[observation + 1:]],
                 "insert": [*lines[:observation], foreign, *lines[observation:]]}
        for name, edited in edits.items():
            with self.subTest(name):
                self.write(edited)
                with self.assertRaises(Tampered) as caught:
                    Store(self.path, replay=Replay())
                self.assertIn(f"line {observation + 1} of", str(caught.exception))

    def test_truncated_or_rewritten_log_fails_its_anchor(self):
        anchor = self.populated().freeze()
        lines = self.lines()
        rewritten = chained([*lines[:LIBRARY_SIZE], *lines[LIBRARY_SIZE + 1:]])
        for edited in [*(lines[:kept] for kept in range(len(lines))), rewritten]:
            self.write(edited)
            with self.assertRaises(Tampered) as caught:
                Store(self.path, replay=Replay(), anchor=anchor)
            self.assertIn("truncated or rewritten", str(caught.exception))
            self.assertIn(anchor, str(caught.exception))
        self.path.unlink()
        with self.assertRaises(Tampered) as caught:
            Store(self.path, replay=Replay(), anchor=anchor)
        self.assertIn(anchor, str(caught.exception))

    def test_anchor_admits_a_log_that_grew(self):
        store = self.populated()
        anchor = store.freeze()
        self.assertEqual(Store(self.path, replay=Replay(), anchor=anchor).freeze(), anchor)
        store.add(Status.CONJECTURE, {"later": "round"}, {}, source=Source.MODEL, round=1)
        self.assertEqual(Store(self.path, replay=Replay(), anchor=anchor).freeze(),
                         store.freeze())

    def test_contradiction_in_a_log_is_an_alarm(self):
        store = Store(self.path, replay=Replay())
        store.invalidate(decide(store, Status.REFUTED, NEGATIVE).id, "checker upgraded")
        with unsound():
            decide(store, Status.THEOREM, NEGATIVE)
        refutation, _, theorem = self.lines()
        self.write(chained([refutation, theorem]))
        with unsound(), self.assertRaises(Contradiction):
            Store(self.path, replay=Replay())

    def test_reordered_and_truncated_lines_are_rejected(self):
        self.populated()
        lines = self.lines()
        self.write([lines[LIBRARY_SIZE], *lines[:LIBRARY_SIZE], *lines[LIBRARY_SIZE + 1:]])
        with self.assertRaises(Tampered):
            Store(self.path, replay=Replay())
        self.write([*lines[:-1], lines[-1][:-5]])
        with self.assertRaises(Tampered):
            Store(self.path, replay=Replay())


LEAN = None
try:
    lake_path()
except LeanUnavailable as exc:
    LEAN = f"Lean replay skipped: {exc}"


@unittest.skipIf(LEAN, LEAN)
class LeanAdmission(unittest.TestCase):
    def test_kernel_and_lean_admit_a_theorem(self):
        store = Store(replay=LeanReplay())
        record = store.prove(AMGM, AMGM_TREE, source=Source.MODEL, round=0)
        self.assertEqual(store.view().status(record.id), Status.THEOREM)
        self.assertEqual(record.provenance.checkers["replay"], LeanReplay().version)
        self.assertEqual(store.view().lemmas(),
                         [{"id": lemma_id(AMGM), "statement": AMGM, "proof": AMGM_TREE}])

    def test_the_replay_refuses_a_proof_of_another_statement(self):
        request = {"version": VERSION, "problem": AMGM,
                   "evidence": {"kind": "proof", "lemmas": [], "tree": AMGM_TREE}}
        self.assertFalse(LeanReplay()(tamper(request)))


if __name__ == "__main__":
    unittest.main()
