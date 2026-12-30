"""The baseline contract: `solve(problem, budget) -> evidence | None`, judged only by RLS."""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from ananta.rls import VERSION, check_request

Evidence = dict
Solve = Callable[[dict, "Budget"], Evidence | None]


class OutOfBudget(Exception):
    """The wall-clock or checker-call budget ran out."""


@dataclass
class Budget:
    seconds: float
    checker_calls: int = 1 << 30
    started: float = field(default_factory=time.perf_counter)
    calls: int = 0
    trace: list[str] = field(default_factory=list)

    def left(self) -> float:
        return self.seconds - (time.perf_counter() - self.started)

    def tick(self) -> None:
        if self.left() <= 0:
            raise OutOfBudget("wall clock")

    def check(self, problem: dict, evidence: Evidence) -> dict:
        """A counted kernel call a baseline may use to choose among its own candidates."""
        self.tick()
        if self.calls >= self.checker_calls:
            raise OutOfBudget("checker calls")
        self.calls += 1
        result = check_request({"version": VERSION, "problem": problem, "evidence": evidence})
        self.trace.append(f"kernel {result['status']} {result['rule']}")
        return result


@dataclass(frozen=True)
class Attempt:
    verdict: str
    status: str
    rule: str
    seconds: float
    checker_calls: int
    evidence: Evidence | None
    note: str
    trace: tuple[str, ...]

    @property
    def solved(self) -> bool:
        return self.verdict in ("PROVED", "REFUTED")


def attempt(solve: Solve, problem: dict, budget: Budget) -> Attempt:
    """Run an untrusted baseline; only the kernel's verdict on its evidence counts."""
    note = ""
    try:
        evidence = solve(problem, budget)
    except OutOfBudget as exc:
        evidence, note = None, "budget" if str(exc) == "wall clock" else "checker calls"
    seconds = time.perf_counter() - budget.started
    if evidence is None:
        return Attempt("UNKNOWN", "NO_ANSWER", "", seconds, budget.calls, None, note or "gave up",
                       tuple(budget.trace))
    result = check_request({"version": VERSION, "problem": problem, "evidence": evidence})
    return Attempt(result["verdict"], result["status"], result["rule"], seconds,
                   budget.calls + 1, evidence, note, tuple(budget.trace))


def attempt_part(solve: Solve, problem: dict, budget: Budget, seconds: float = math.inf
                 ) -> Attempt:
    """Another baseline's attempt at a part of the goal, inside `budget` and on its account. The
    part may use up its own seconds, but the calls it runs out of are the whole budget's."""
    part = Budget(min(seconds, budget.left()), budget.checker_calls - budget.calls)
    found = attempt(solve, problem, part)
    budget.calls += found.checker_calls
    if found.note == "checker calls":
        raise OutOfBudget(found.note)
    return found
