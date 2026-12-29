"""Which goals the searches for lemma images take on.

An image of a sextic lemma has degree 6 and depends on two directions, so a goal of lower degree or
in one variable holds none, and a goal with a point below zero has no proof at all. Every refusal
leaves its reason in the trace.
"""

from collections.abc import Container

from ananta.domains.algebra import Poly, degree
from ananta.rls.polynomial import LimitExceeded
from ananta.rls.statement import statement

from . import enumeration, refute
from .core import Budget

LOCAL_SEARCHES = 8


def _refusal(poly: Poly, arity: int, budget: Budget, variables: int, degrees: Container[int]
             ) -> str | None:
    if not 2 <= arity <= variables:
        return f"{arity} variables"
    if degree(poly) not in degrees:
        return f"degree {degree(poly)}"
    if (not enumeration.nonnegative_on(poly, enumeration.grid(arity))
            or refute.negative_point(poly, budget, LOCAL_SEARCHES)):
        return "a point below zero"
    return None


def reach(problem: dict, budget: Budget, variables: int, degrees: Container[int]) -> Poly | None:
    """The goal, if the kernel can read it, it has at most this many variables and one of these
    degrees, and a quick search finds it nonnegative."""
    try:
        goal = statement(problem)
        refusal = _refusal(goal.target, len(goal.variables), budget, variables, degrees)
    except (ValueError, LimitExceeded) as error:
        refusal = str(error)
    if refusal is None:
        return goal.target
    budget.trace.append(f"out of reach: {refusal}")
    return None
