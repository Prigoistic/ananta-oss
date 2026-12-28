"""Run the classical baselines over RLS-Hard and report solve rate per tier vs wall-clock.

Each attempt runs in a worker process that is killed at the cap, so a solver that ignores its
budget still cannot run over. A solve counts only when the kernel's verdict on the returned
evidence matches the item's checked ground truth and arrives within the budget.

    python -m ananta.evaluation.sos_bench run --seed 0 --per-family 8 --cap 20 --out DIR/seed0
    python -m ananta.evaluation.sos_bench report --cap 20 --out DIR DIR/seed0 DIR/seed1 ...
"""

import argparse
import json
import multiprocessing
import os
import platform
import statistics
import time
from pathlib import Path

from ananta.baselines import BASELINES, Budget, attempt
from ananta.baselines.sdp import NOT_SOS_MARGIN
from ananta.domains import sos

BUDGETS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 60.0, 120.0)
GRACE = 5.0
KERNEL_CONTROLS = ("E.broken",)


def _serve(connection):
    while True:
        task = connection.recv()
        if task is None:
            return
        name, problem, seconds = task
        result = attempt(BASELINES[name], problem, Budget(seconds))
        connection.send({"verdict": result.verdict, "status": result.status,
                         "rule": result.rule, "seconds": result.seconds,
                         "checker_calls": result.checker_calls, "note": result.note,
                         "trace": list(result.trace),
                         "evidence_bytes": len(json.dumps(result.evidence))
                         if result.evidence else 0})


class Worker:
    """One process per baseline run; replaced whenever an attempt overruns its cap."""

    def __init__(self):
        self.context = multiprocessing.get_context("spawn")
        self._start()

    def _start(self):
        self.connection, child = self.context.Pipe()
        self.process = self.context.Process(target=_serve, args=(child,), daemon=True)
        self.process.start()

    def run(self, name: str, problem: dict, seconds: float) -> dict:
        started = time.perf_counter()
        self.connection.send((name, problem, seconds))
        if self.connection.poll(seconds + GRACE):
            return self.connection.recv()
        self.process.kill()
        self.process.join()
        self._start()
        return {"verdict": "UNKNOWN", "status": "TIMEOUT", "rule": "",
                "seconds": time.perf_counter() - started, "checker_calls": None,
                "note": "killed at cap", "trace": [], "evidence_bytes": 0}

    def close(self):
        self.connection.send(None)
        self.process.join(timeout=5)


def run(items: list[sos.Item], baselines, cap: float, label: str) -> list[dict]:
    rows = []
    for name in baselines:
        worker = Worker()
        for item in items:
            if item.family in KERNEL_CONTROLS:
                continue
            outcome = worker.run(name, item.problem, cap)
            rows.append({"run": label, "baseline": name, "item": item.id, "tier": item.tier,
                         "family": item.family, "knobs": item.knobs,
                         "truth": item.expect["verdict"], **outcome,
                         "correct": outcome["verdict"] == item.expect["verdict"]})
            print(json.dumps({k: rows[-1][k] for k in ("run", "baseline", "family", "verdict",
                                                        "status", "seconds", "note")}),
                  flush=True)
        worker.close()
    return rows


def _solved(row, budget):
    return row["correct"] and row["seconds"] <= budget


def curves(rows: list[dict], budgets=BUDGETS) -> dict:
    """Solve rate per tier, baseline and budget: mean, min and max across runs."""
    runs = sorted({r["run"] for r in rows})
    names = sorted({r["baseline"] for r in rows})
    out = {}
    for tier in sorted({r["tier"] for r in rows}):
        out[tier] = {}
        for name in [*names, "portfolio"]:
            per_budget = {}
            for budget in budgets:
                rates = []
                for run_ in runs:
                    scope = [r for r in rows if r["tier"] == tier and r["run"] == run_]
                    items = {r["item"] for r in scope}
                    if not items:
                        continue
                    chosen = scope if name == "portfolio" else [r for r in scope
                                                                if r["baseline"] == name]
                    solved = {r["item"] for r in chosen if _solved(r, budget)}
                    rates.append(len(solved) / len(items))
                per_budget[str(budget)] = {"mean": statistics.fmean(rates), "min": min(rates),
                                           "max": max(rates), "runs": len(rates)}
            out[tier][name] = per_budget
    return out


def by_family(rows: list[dict], budget: float) -> dict:
    out = {}
    for family in sorted({r["family"] for r in rows}):
        scope = [r for r in rows if r["family"] == family]
        items = {(r["run"], r["item"]) for r in scope}
        entry = {"items": len(items)}
        for name in sorted({r["baseline"] for r in scope}):
            solved = {(r["run"], r["item"]) for r in scope
                      if r["baseline"] == name and _solved(r, budget)}
            entry[name] = round(len(solved) / len(items), 3)
        entry["portfolio"] = round(len({(r["run"], r["item"]) for r in scope
                                        if _solved(r, budget)}) / len(items), 3)
        out[family] = entry
    return out


def failure_mode(row: dict) -> str:
    """Why an attempt on a true item produced no accepted proof, read from its trace."""
    trace = row.get("trace", [])
    if row["status"] == "TIMEOUT":
        return "killed at cap"
    if any(t.startswith("kernel") and "CHECKED" not in t for t in trace):
        return "kernel rejected candidate"
    if any("rounding not PSD" in t for t in trace):
        return "rounding not PSD (boundary Gram)"
    margins = [float(t.split("margin=")[1]) for t in trace if "margin=" in t]
    if row["note"] == "budget":
        return "budget ran out"
    if margins and max(margins) < NOT_SOS_MARGIN:
        return "no SOS under multiplier menu (numerical)"
    return "search exhausted"


def failures(rows: list[dict]) -> dict:
    """Failure modes of proving baselines on true items, counted per baseline and tier."""
    out: dict[str, dict[str, dict[str, int]]] = {}
    for r in rows:
        if r["truth"] == "PROVED" and not r["correct"] and r["baseline"] != "refute":
            modes = out.setdefault(r["baseline"], {}).setdefault(r["tier"], {})
            mode = failure_mode(r)
            modes[mode] = modes.get(mode, 0) + 1
    return out


def by_knob(rows: list[dict], budget: float) -> dict:
    """Portfolio solve rate per family and per value of each knob that varies."""
    out = {}
    for family in sorted({r["family"] for r in rows}):
        scope = [r for r in rows if r["family"] == family]
        keys = {k for r in scope for k, v in r["knobs"].items() if not isinstance(v, list)}
        entry = {}
        for key in sorted(keys):
            groups: dict[str, set] = {}
            solved: dict[str, set] = {}
            for r in scope:
                value = str(r["knobs"].get(key))
                groups.setdefault(value, set()).add((r["run"], r["item"]))
                if _solved(r, budget):
                    solved.setdefault(value, set()).add((r["run"], r["item"]))
            if len(groups) > 1:
                entry[key] = {v: f"{len(solved.get(v, ()))}/{len(items)}"
                              for v, items in sorted(groups.items())}
        out[family] = entry
    return out


def timing_spread(rows: list[dict]) -> dict:
    """Per baseline, the spread of solve times on items solved in every run."""
    out = {}
    for name in sorted({r["baseline"] for r in rows}):
        times: dict[str, list[float]] = {}
        for r in rows:
            if r["baseline"] == name and r["correct"]:
                times.setdefault(r["item"], []).append(r["seconds"])
        spreads = [max(t) / min(t) for t in times.values() if len(t) > 1 and min(t) > 0]
        out[name] = {"items": len(spreads),
                     "median_max_over_min": statistics.median(spreads) if spreads else None}
    return out


def controls(items: list[sos.Item]) -> dict:
    broken = [i for i in items if i.family in KERNEL_CONTROLS]
    return {"broken_trees": len(broken), "rejected_as_expected": sum(map(sos.verify, broken)),
            "by_corruption": sorted({i.knobs["corruption"] for i in broken})}


def write_benchmark(items: list[sos.Item], seed: int, out: Path) -> None:
    with (out / f"items_seed{seed}.jsonl").open("w") as stream:
        for item in items:
            stream.write(json.dumps(item.record(), sort_keys=True, separators=(",", ":")) + "\n")
    (out / f"splits_seed{seed}.json").write_text(json.dumps(sos.manifest(items), indent=1))


def _run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    items = sos.generate(args.seed, args.per_family)
    write_benchmark(items, args.seed, args.out)
    rows = run(items, args.baselines, args.cap, f"seed{args.seed}")
    for repeat in range(args.repeat_timing):
        rows += run(items, args.baselines, args.cap, f"seed{args.seed}-repeat{repeat}")
    with (args.out / "attempts.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    (args.out / "setup.json").write_text(json.dumps({
        "seed": args.seed, "per_family": args.per_family, "cap_seconds": args.cap,
        "baselines": args.baselines, "repeat_timing": args.repeat_timing,
        "machine": platform.platform(), "python": platform.python_version(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "load_average_at_end": os.getloadavg(), "items": len(items),
        "kernel_controls": controls(items)}, indent=1))


def _report(args):
    rows, setups = [], []
    for directory in args.runs:
        setups.append(json.loads((directory / "setup.json").read_text()))
        with (directory / "attempts.jsonl").open() as stream:
            rows += [json.loads(line) for line in stream]
    primary = [r for r in rows if "-repeat" not in r["run"]]
    seeds_with_repeats = {r["run"].split("-")[0] for r in rows if "-repeat" in r["run"]}
    budgets = [b for b in BUDGETS if b <= args.cap]
    tiers: dict[str, set[str]] = {}
    for r in primary:
        tiers.setdefault(r["tier"], set()).add(r["family"])
    report = {
        "setup": {"runs": setups, "budgets": budgets,
                  "tier_families": {t: sorted(f) for t, f in sorted(tiers.items())},
                  "attempts_per_tier_and_baseline": {
                      t: len([r for r in primary if r["tier"] == t]) // len(
                          {r["baseline"] for r in primary}) for t in sorted(tiers)}},
        "solve_rate": curves(primary, budgets),
        "by_family_at_cap": by_family(primary, args.cap),
        "by_knob_at_cap": by_knob(primary, args.cap),
        "proving_failure_modes": failures(primary),
        "timing_spread": timing_spread([r for r in rows
                                        if r["run"].split("-")[0] in seeds_with_repeats]),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(report, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run", help="generate one seed's items and attempt them")
    one.add_argument("--seed", type=int, required=True)
    one.add_argument("--per-family", type=int, default=8)
    one.add_argument("--cap", type=float, default=20.0)
    one.add_argument("--repeat-timing", type=int, default=0,
                     help="extra runs over the same items to measure timing spread")
    one.add_argument("--baselines", nargs="+", default=list(BASELINES))
    one.add_argument("--out", type=Path, required=True)
    one.set_defaults(handler=_run)
    many = commands.add_parser("report", help="aggregate run directories into results.json")
    many.add_argument("--cap", type=float, default=20.0)
    many.add_argument("--out", type=Path, required=True)
    many.add_argument("runs", type=Path, nargs="+")
    many.set_defaults(handler=_report)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
