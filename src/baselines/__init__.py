"""Classical RLS-Hard baselines behind one contract; the RLS kernel judges every answer."""

from . import enumeration, refute, sdp
from .core import Attempt, Budget, OutOfBudget, Solve, attempt

BASELINES: dict[str, Solve] = {
    "sdp_full": sdp.solve_full,
    "sdp_newton": sdp.solve_newton,
    "enumerate": enumeration.solve,
    "refute": refute.solve,
}

__all__ = ["BASELINES", "Attempt", "Budget", "OutOfBudget", "Solve", "attempt"]
