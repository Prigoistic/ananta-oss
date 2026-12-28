"""The verified library: an append-only, content-addressed store of typed records and rules.

Statuses and their use policy follow docs/design/2026-12-22-ananta-end-to-end-design.md §5.
An entry's id is the SHA-256 of its canonical JSON. A rule names a way to act on a goal; it is
declared by a person and proves nothing. Staleness and ablation are derived
from the log, never written into earlier records.

Each log line is the canonical JSON of an entry, its id and `head`, the chain head after it:
the SHA-256 of the previous head followed by the id, starting from the SHA-256 of nothing.
Loading recomputes the chain and rejects a line moved, dropped or inserted without rewriting
the heads after it. The chain has no key, so a log cut at a line boundary or rewritten with
fresh heads still loads; to catch those, record `freeze()` outside the file and pass it back
as `anchor`.
"""

import copy
import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol

from .checker import VERSION, check_request, lemma_id
from .lean import PROJECT, run_requests
from .rules import Rule
from .statement import canonical, digest, fields


class Status(Enum):
    AXIOM = "AXIOM"
    THEOREM = "THEOREM"
    CONJECTURE = "CONJECTURE"
    REFUTED = "REFUTED"
    OBSERVATION = "OBSERVATION"
    HEURISTIC = "HEURISTIC"
    STALE = "STALE"


class Source(Enum):
    KERNEL = "kernel"
    MODEL = "model"
    GENERATOR = "generator"
    HUMAN = "human"


@dataclass(frozen=True)
class Policy:
    discharges: bool
    label: str | None
    action: bool
    prior: bool


POLICY = {
    Status.AXIOM: Policy(discharges=True, label=None, action=True, prior=True),
    Status.THEOREM: Policy(discharges=True, label="positive", action=True, prior=True),
    Status.REFUTED: Policy(discharges=False, label="negative", action=False, prior=True),
    Status.CONJECTURE: Policy(discharges=False, label="unlabelled", action=False, prior=True),
    Status.OBSERVATION: Policy(discharges=False, label="unlabelled", action=False, prior=True),
    Status.HEURISTIC: Policy(discharges=False, label=None, action=False, prior=True),
    Status.STALE: Policy(discharges=False, label=None, action=False, prior=False),
}
UNCHECKED = frozenset({Status.AXIOM, Status.CONJECTURE, Status.OBSERVATION, Status.HEURISTIC})
GENESIS = hashlib.sha256(b"").hexdigest()


class Refused(ValueError):
    """The record breaks an admission rule; nothing was written."""


class Disagreement(RuntimeError):
    """The Python kernel proved a statement that the replay checker rejected."""


class Tampered(ValueError):
    """The log on disk was altered, or a line in it would not be admitted today."""


class Contradiction(RuntimeError):
    """A statement would be both an active THEOREM and REFUTED, so a checker is unsound."""


class Replay(Protocol):
    version: str

    def __call__(self, request: dict) -> bool: ...


class LeanReplay:
    """Replay a proof request in Lean 4 + Mathlib with the axiom audit of `ananta.rls.lean`."""

    def __init__(self, timeout: float = 1800):
        self.timeout = timeout

    @property
    def version(self) -> str:
        return (PROJECT / "lean-toolchain").read_text(encoding="utf-8").strip()

    def __call__(self, request: dict) -> bool:
        return run_requests({"admit": request}, timeout=self.timeout)["admit"].accepted


def _chain(head: str, identifier: str) -> str:
    return hashlib.sha256((head + identifier).encode()).hexdigest()


def _contradiction(theorem: str, refutation: str) -> Contradiction:
    return Contradiction(f"THEOREM {theorem} and REFUTED {refutation} decide one statement both "
                         "ways: a checker is unsound")


@dataclass(frozen=True)
class Provenance:
    source: Source
    round: int
    checkers: dict

    def entry(self) -> dict:
        return {"source": self.source.value, "round": self.round, "checkers": self.checkers}


@dataclass(frozen=True)
class Record:
    id: str
    status: Status
    statement: object
    evidence: dict
    provenance: Provenance
    dependencies: tuple[str, ...]

    def entry(self) -> dict:
        return {"type": "record", "status": self.status.value, "statement": self.statement,
                "evidence": self.evidence, "provenance": self.provenance.entry(),
                "dependencies": list(self.dependencies)}


@dataclass(frozen=True)
class Invalidation:
    id: str
    target: str
    reason: str

    def entry(self) -> dict:
        return {"type": "stale", "target": self.target, "reason": self.reason}


Entry = Record | Invalidation | Rule


def _parse(entry) -> Entry:
    """Build an entry from JSON; its id is the hash of the canonical form."""
    entry = json.loads(canonical(entry))
    identifier = digest(entry)
    if type(entry) is dict and entry.get("type") == "stale":
        fields(entry, ("type", "target", "reason"), "invalidation")
        if type(entry["target"]) is not str or type(entry["reason"]) is not str:
            raise ValueError("invalidation target and reason must be strings")
        return Invalidation(identifier, entry["target"], entry["reason"])
    if type(entry) is dict and entry.get("type") == "rule":
        return _rule(entry)
    fields(entry, ("type", "status", "statement", "evidence", "provenance", "dependencies"),
           "record")
    if entry["type"] != "record":
        raise ValueError(f"unknown entry type {entry['type']!r}")
    provenance, dependencies = entry["provenance"], entry["dependencies"]
    fields(provenance, ("source", "round", "checkers"), "provenance")
    if type(provenance["round"]) is not int or provenance["round"] < 0:
        raise ValueError("round must be a nonnegative integer")
    if type(provenance["checkers"]) is not dict or type(entry["evidence"]) is not dict:
        raise ValueError("checkers and evidence must be objects")
    if (type(dependencies) is not list or any(type(d) is not str for d in dependencies)
            or dependencies != sorted(set(dependencies))):
        raise ValueError("dependencies must be a sorted list of distinct record ids")
    return Record(identifier, Status(entry["status"]), entry["statement"], entry["evidence"],
                  Provenance(Source(provenance["source"]), provenance["round"],
                             provenance["checkers"]),
                  tuple(dependencies))


def _rule(entry: dict) -> Rule:
    fields(entry, ("type", "source", "name", "version", "conclusion", "obligations", "soundness"),
           "rule")
    if entry["source"] != Source.HUMAN.value:
        raise ValueError("only a person declares a rule")
    if type(entry["obligations"]) is not list:
        raise ValueError("a rule's obligations must be a list")
    return Rule(entry["name"], entry["version"], entry["conclusion"],
                tuple(entry["obligations"]), entry["soundness"])


def _record(status, statement, evidence, source, round, checkers, dependencies) -> Record:
    return _parse({"type": "record", "status": status.value, "statement": statement,
                   "evidence": evidence,
                   "provenance": {"source": source.value, "round": round,
                                  "checkers": checkers},
                   "dependencies": sorted(set(dependencies))})


def _dependents(records: dict[str, Record], seeds: Iterable[str]) -> frozenset[str]:
    closed = set(seeds)
    for record in records.values():
        if closed.intersection(record.dependencies):
            closed.add(record.id)
    return frozenset(closed)


def _cited(tree) -> set[str]:
    cited, stack = set(), [tree]
    while stack:
        node = stack.pop()
        if type(node) is dict:
            if node.get("rule") == "lemma" and type(node.get("id")) is str:
                cited.add(node["id"])
            stack.extend(node.values())
        elif type(node) is list:
            stack.extend(node)
    return cited


class View:
    """An immutable reading of a log prefix, optionally with records or rules ablated."""

    def __init__(self, entries: tuple[Entry, ...], hidden: frozenset[str] = frozenset()):
        self._entries, self._seeds = entries, hidden
        records = {e.id: e for e in entries if isinstance(e, Record)}
        invalidated = {e.target for e in entries if isinstance(e, Invalidation)}
        self._stale = _dependents(records, invalidated)
        removed = _dependents(records, hidden)
        self._records = {i: r for i, r in records.items() if i not in removed}
        self._theorems = self._active(Status.THEOREM)
        self._refutations = self._active(Status.REFUTED)
        self._declared = {e.id for e in entries if isinstance(e, Rule)} - hidden
        self._rules = {e.name: e for e in entries if isinstance(e, Rule)
                       and e.id in self._declared - invalidated}

    def _active(self, status: Status) -> dict[str, str]:
        return {lemma_id(r.statement): i for i, r in self._records.items()
                if self.status(i) is status}

    def __contains__(self, identifier: str) -> bool:
        return identifier in self._records

    def get(self, identifier: str) -> Record:
        return self._records[identifier]

    def status(self, identifier: str) -> Status:
        record = self._records[identifier]
        return Status.STALE if identifier in self._stale else record.status

    def theorem(self, statement: str) -> str:
        """Record id of the active THEOREM proving the statement with this lemma id."""
        return self._theorems[statement]

    def records(self) -> list[Record]:
        return list(self._records.values())

    def rules(self) -> list[Rule]:
        """The active rules, in log order."""
        return list(self._rules.values())

    def rule(self, name: str) -> Rule:
        return self._rules[name]

    def without(self, identifiers: Iterable[str]) -> "View":
        """Hide the given records or rules and every record that depends on them. An id that names
        no entry is a KeyError: a statement id or a rule's name would hide nothing."""
        identifiers = frozenset(identifiers)
        if unknown := identifiers - {e.id for e in self._entries}:
            raise KeyError(f"no such entry: {', '.join(sorted(unknown))}")
        return View(self._entries, self._seeds | identifiers)

    def lemmas(self, cited: Iterable[str] | None = None) -> list[dict]:
        """Active theorems as `check_proof` lemmas, in log (hence dependency) order.

        With `cited` statement ids, only those theorems and their transitive dependencies. They
        are copies: an edit to one never reaches the view.
        """
        chosen = set(self._theorems.values())
        if cited is not None:
            direct = {self._theorems[s] for s in cited if s in self._theorems}
            chosen = direct.union(*(self._records[i].dependencies for i in direct))
        return [{"id": lemma_id(r.statement), "statement": copy.deepcopy(r.statement),
                 "proof": copy.deepcopy(r.evidence["tree"])}
                for i, r in self._records.items() if i in chosen]

    def admit(self, entry: Entry) -> dict | None:
        """Raise Refused unless `entry` may follow this view; return a THEOREM's request.

        Raise Contradiction if the kernel proves a statement that has an active REFUTED record,
        or refutes one that has an active THEOREM.
        """
        if isinstance(entry, Invalidation):
            if entry.target not in self and entry.target not in self._declared:
                raise Refused(f"cannot invalidate unknown entry {entry.target}")
            return None
        if isinstance(entry, Rule):
            if entry.name in self._rules:
                raise Refused(f"rule {entry.name} is already active; invalidate it first")
            return None
        if entry.status is Status.AXIOM and entry.provenance.source is not Source.HUMAN:
            raise Refused("only human review admits an AXIOM")
        for dependency in entry.dependencies:
            if dependency not in self or not POLICY[self.status(dependency)].discharges:
                raise Refused(f"dependency {dependency} is not an active THEOREM or AXIOM")
        if entry.status in UNCHECKED:
            return None
        if entry.status is Status.REFUTED:
            return self._refutation(entry)
        if entry.status is Status.THEOREM:
            return self._theorem(entry)
        raise Refused(f"{entry.status.value} is derived from the log; use invalidate()")

    def _refutation(self, record: Record) -> None:
        request = {"version": VERSION, "problem": record.statement, "evidence": record.evidence}
        result = check_request(request)
        if record.evidence.get("kind") != "counterexample" or result["verdict"] != "REFUTED":
            raise Refused(f"kernel did not refute: {result['status']} {result['rule']}")
        theorem = self._theorems.get(lemma_id(record.statement))
        if theorem is not None:
            raise _contradiction(theorem, record.id)
        if record.dependencies:
            raise Refused("a refutation rests on its counterexample alone")

    def _theorem(self, record: Record) -> dict:
        if record.evidence.keys() != {"kind", "tree"} or record.evidence["kind"] != "proof":
            raise Refused("theorem evidence must be exactly a proof kind and tree")
        tree = record.evidence["tree"]
        request = {"version": VERSION, "problem": record.statement,
                   "evidence": {"kind": "proof", "lemmas": self.lemmas(_cited(tree)),
                                "tree": tree}}
        result = check_request(request)
        if result["verdict"] != "PROVED":
            raise Refused(f"kernel did not prove: {result['status']} {result['rule']}")
        statement = lemma_id(record.statement)
        if statement in self._refutations:
            raise _contradiction(record.id, self._refutations[statement])
        if statement in self._theorems:
            raise Refused(f"statement {statement} is already an active THEOREM")
        if sorted(map(self.theorem, result["dependencies"])) != list(record.dependencies):
            raise Refused("dependencies differ from the lemmas the kernel used")
        return request


class Store:
    """Append-only library; `path` is a JSONL log replayed and re-checked on open.

    `anchor` is a `freeze()` head recorded outside the log. Opening raises Tampered unless the
    log's chain passes through it: the log may have grown since, but every line up to the
    anchor must be intact.
    """

    def __init__(self, path: Path | None = None, *, replay: Replay, anchor: str | None = None):
        self.path, self.replay = path, replay
        self._entries: list[Entry] = []
        self._snapshots = {GENESIS: 0}
        self._head = GENESIS
        if path is not None and path.exists():
            self._load(path)
        if anchor is not None and anchor not in self._snapshots:
            raise Tampered(f"{path} never reaches anchor {anchor}: the log was truncated or "
                           "rewritten")

    def _load(self, path: Path) -> None:
        for number, line in enumerate(path.read_bytes().splitlines(), 1):
            try:
                stored = json.loads(line.decode("utf-8"))
                fields(stored, ("id", "entry", "head"), "line")
                entry = _parse(stored["entry"])
                if entry.id != stored["id"]:
                    raise ValueError("id does not match content")
                if stored["head"] != _chain(self._head, entry.id):
                    raise ValueError("head does not continue the chain: a line was moved, "
                                     "dropped or inserted")
                self._append(entry, fresh=False)
            except (ValueError, RecursionError) as exc:
                raise Tampered(f"line {number} of {path}: {exc}") from exc

    def _append(self, entry: Entry, *, fresh: bool) -> None:
        if any(existing.id == entry.id for existing in self._entries):
            raise Refused(f"entry {entry.id} is already in the log")
        request = self.view().admit(entry)
        if fresh and request is not None and not self.replay(request):
            raise Disagreement(f"kernel proved {lemma_id(request['problem'])} but replay "
                               f"{self.replay.version} rejected it")
        head = _chain(self._head, entry.id)
        if fresh and self.path is not None:
            line = canonical({"id": entry.id, "entry": entry.entry(), "head": head})
            with self.path.open("a", encoding="utf-8") as log:
                log.write(line + "\n")
        self._entries.append(entry)
        self._head = head
        self._snapshots[head] = len(self._entries)

    def view(self) -> View:
        return View(tuple(self._entries))

    def freeze(self) -> str:
        """Snapshot id of the log so far: a hash chain over entry ids."""
        return self._head

    def at(self, snapshot: str) -> View:
        return View(tuple(self._entries[:self._snapshots[snapshot]]))

    def prove(self, problem: dict, tree: dict, *, source: Source, round: int) -> Record:
        """Admit a THEOREM once the kernel proves it and the replay checker agrees."""
        view = self.view()
        cited = view.lemmas(_cited(tree))
        dependencies = [view.theorem(lemma["id"]) for lemma in cited]
        record = _record(Status.THEOREM, problem, {"kind": "proof", "tree": tree}, source, round,
                         {"rls": VERSION, "replay": self.replay.version}, dependencies)
        self._append(record, fresh=True)
        return record

    def refute(self, problem: dict, point: dict, *, source: Source, round: int) -> Record:
        record = _record(Status.REFUTED, problem, {"kind": "counterexample", "point": point},
                         source, round, {"rls": VERSION}, ())
        self._append(record, fresh=True)
        return record

    def add(self, status: Status, statement, evidence: dict, *, source: Source, round: int,
            dependencies: Iterable[str] = ()) -> Record:
        """Record an unchecked status: AXIOM (human only), CONJECTURE, OBSERVATION, HEURISTIC."""
        if status not in UNCHECKED:
            raise Refused(f"{status.value} needs prove(), refute() or invalidate()")
        record = _record(status, statement, evidence, source, round, {}, dependencies)
        self._append(record, fresh=True)
        return record

    def declare(self, rule: Rule) -> None:
        """Log a rule a person wrote. One rule of each name is active at a time."""
        self._append(rule, fresh=True)

    def invalidate(self, identifier: str, reason: str) -> Invalidation:
        """Mark a record STALE, and everything depending on it, or retire a rule."""
        entry = _parse({"type": "stale", "target": identifier, "reason": reason})
        self._append(entry, fresh=True)
        return entry


def load(path: Path, anchor: str) -> View:
    """The log at `path` as it stood at `anchor`, re-checked by the kernel but not by Lean."""
    return Store(path, replay=LeanReplay(), anchor=anchor).at(anchor)
