"""The verified library: admission, staleness, ablation, freezing and persistence."""

import hashlib
import json
import random
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path

from src.rls import VERSION, check_proof, lemma_id
from src.rls.lean import LeanUnavailable, lake_path
from src.rls.ontology import (
    POLICY,
    Disagreement,
    LeanReplay,
    Policy,
    Refused,
    Source,
    Status,
    Store,
    Tampered,
)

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
        negative = problem([[[1, 0], [1, 1]]])
        record = store.refute(negative, {"a": [-1, 1], "b": [0, 1]},
                              source=Source.MODEL, round=0)
        self.assertEqual(store.view().status(record.id), Status.REFUTED)
        with self.assertRaises(Refused):
            store.refute(negative, {"a": [1, 1], "b": [0, 1]}, source=Source.MODEL, round=0)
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
        store.refute(problem([[[1, 0], [1, 1]]]), {"a": [-1, 1], "b": [0, 1]},
                     source=Source.MODEL, round=0)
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
        store.add(Status.CONJECTURE, problem([[[1, 0], [1, 1]]]), {"kind": "proof",
                  "tree": AMGM_TREE}, source=Source.MODEL, round=0)
        entry = dict(json.loads(self.lines()[0])["entry"], status="THEOREM")
        canonical = json.dumps(entry, sort_keys=True, separators=(",", ":"))
        self.write([json.dumps({"id": hashlib.sha256(canonical.encode()).hexdigest(),
                                "entry": entry})])
        with self.assertRaises(Tampered) as caught:
            Store(self.path, replay=Replay())
        self.assertIn("line 1", str(caught.exception))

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


if __name__ == "__main__":
    unittest.main()
