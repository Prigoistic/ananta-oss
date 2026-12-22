"""S0 gate: every v0 certificate round-trips through actions and tokens to a kernel proof.

    python experiments/sleb_v0/s0_roundtrip.py --out experiments/sleb_v0/s0_roundtrip.json

Exits 1 if any certificate fails. It also measures what S1 and S2 are sized from: token lengths
of states and actions, the time `extend` takes on an open step and on a closing step (which
includes the kernel's check of the whole path), the time of a separate final kernel check, and
how many training items repeat an evaluation item. A state after the first action shows that
action's diagnostic, residual included, so its length is the most a state along a path can need.
"""

import argparse
import json
import platform
import statistics
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

from ananta.domains import sos
from ananta.rls import VERSION, check_request
from ananta.rls.statement import statement
from ananta.sleb import imitation, tokens
from ananta.sleb.actions import Step, diagnose, evidence, extend
from ananta.sleb.library import standard

EVALUATION_SEEDS = (0, 1, 2)
TRAINING_SEEDS = tuple(range(1000, 1010))


def _spread(values) -> dict:
    ordered = sorted(values)
    return {"median": statistics.median(ordered), "max": ordered[-1], "n": len(ordered)}


def round_trip(item, library) -> dict:
    """One certificate through path, extend, tokens and the kernel, with its measurements."""
    claim = statement(item.problem)
    arity, goal = len(claim.variables), claim.target
    actions = imitation.path(item.evidence["tree"], arity, library)
    row = {"family": item.family, "id": item.id, "path": len(actions), "states": [],
           "actions": [], "open_ms": [], "closing_ms": [], "places": [], "terms": [],
           "failure": None}
    steps, diagnostic = [], None
    for action in actions:
        try:
            state = tokens.encode_state(library, goal, arity, diagnostic)
            encoded = tokens.encode_action(action, arity)
        except tokens.Overflow as exc:
            row["failure"] = f"tokens overflow: {exc}"
            return row
        if tokens.decode_action(encoded, arity) != action:
            row["failure"] = "action tokens do not round-trip"
            return row
        lanes = tokens.channel(state + encoded)
        row["states"].append(len(state))
        row["truncated"] = row.get("truncated", 0) + ("[TRUNC]" in state)
        row["actions"].append(len(encoded))
        row["terms"].append(max(term for _, term, _ in lanes))
        row["places"].append(max(place for _, _, place in lanes))
        started = time.perf_counter()
        outcome = extend(claim, steps, action, library)
        elapsed = 1000 * (time.perf_counter() - started)
        if not isinstance(outcome, Step) or outcome.dead:
            row["failure"] = f"extend gave {diagnose(outcome).code}"
            return row
        row["closing_ms" if outcome.closed else "open_ms"].append(elapsed)
        steps.append(outcome)
        goal, diagnostic = outcome.rest, diagnose(outcome)
    if not steps[-1].closed:
        row["failure"] = "the path does not close"
        return row
    started = time.perf_counter()
    result = check_request({"version": VERSION, "problem": item.problem,
                            "evidence": evidence(steps, library)})
    row["kernel_ms"] = 1000 * (time.perf_counter() - started)
    if result["verdict"] != "PROVED":
        row["failure"] = f"kernel {result['status']} {result['rule']}"
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--per-family", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    library = standard()
    evaluation_ids = set()
    rows = []
    for seed in EVALUATION_SEEDS + TRAINING_SEEDS:
        for item in sos.generate(seed, args.per_family, imitation.FAMILIES):
            row = round_trip(item, library)
            row["split"] = "evaluation" if seed in EVALUATION_SEEDS else "training"
            row["repeats_evaluation"] = row["split"] == "training" and item.id in evaluation_ids
            if seed in EVALUATION_SEEDS:
                evaluation_ids.add(item.id)
            rows.append(row)
    library_tokens = tokens.encode_state(library, {(0,): Fraction(1)}, 1).index("[GOAL]")
    families = {}
    for family in imitation.FAMILIES:
        scope = [r for r in rows if r["family"] == family]
        families[family] = {
            "items": len(scope),
            "round_trips": sum(r["failure"] is None for r in scope),
            "path_lengths": dict(sorted(Counter(r["path"] for r in scope).items())),
            "root_state_tokens": _spread(r["states"][0] for r in scope),
            "later_state_tokens": _spread(n for r in scope for n in r["states"][1:])
            if any(len(r["states"]) > 1 for r in scope) else None,
            "truncated_diagnostics": sum(r.get("truncated", 0) for r in scope),
            "action_tokens": _spread(n for r in scope for n in r["actions"]),
            "training_items_repeating_evaluation": sum(r["repeats_evaluation"] for r in scope),
        }
    passed = [r for r in rows if r["failure"] is None]
    report = {
        "machine": platform.platform(), "python": platform.python_version(),
        "seeds": {"evaluation": list(EVALUATION_SEEDS), "training": list(TRAINING_SEEDS)},
        "per_family": args.per_family,
        "context": {"tokens": tokens.CONTEXT, "action_room": tokens.ACTION_ROOM,
                    "library_tokens": library_tokens, "vocabulary": len(tokens.VOCAB)},
        "families": families,
        "open_step_ms": _spread(ms for r in rows for ms in r["open_ms"]),
        "closing_step_ms": _spread(ms for r in rows for ms in r["closing_ms"]),
        "kernel_check_ms": _spread(r["kernel_ms"] for r in passed),
        "max_term_index": max(t for r in rows for t in r["terms"]),
        "max_digit_place": max(p for r in rows for p in r["places"]),
        "failures": [{k: r[k] for k in ("family", "id", "failure")} for r in rows
                     if r["failure"] is not None],
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"items": len(rows), "round_trips": len(passed),
                      "failures": len(report["failures"])}))
    sys.exit(1 if report["failures"] else 0)


if __name__ == "__main__":
    main()
