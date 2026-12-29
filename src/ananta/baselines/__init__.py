"""Classical RLS-Hard baselines behind one contract; the RLS kernel judges every answer."""

from . import below, columns, descent, enumeration, lemma, outliers, plane, refute, sdp, slices
from .core import Attempt, Budget, OutOfBudget, Solve, attempt

BASELINES: dict[str, Solve] = {
    "sdp_full": sdp.solve_full,
    "sdp_newton": sdp.solve_newton,
    "enumerate": enumeration.solve,
    "refute": refute.solve,
    "lemma": lemma.solve,
    "lemma_all": lemma.solve_all,
    "slices": slices.solve,
    "slices_all": slices.solve_all,
    "columns": columns.solve,
    "below": below.solve,
    "descent": descent.solve,
    "plane": plane.solve,
    "outliers": outliers.solve,
}

__all__ = ["BASELINES", "Attempt", "Budget", "OutOfBudget", "Solve", "attempt"]
