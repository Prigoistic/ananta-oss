"""Python and Lean must agree on every RLS-Hard request (planner item B3).

For the items of each run directory, the generator's certificates and every answer an attempt
row records as correct are checked by the RLS kernel, and each one with proof or Gram evidence
is replayed in Lean 4. The runs store only an answer's size, so each answer is regenerated
from its problem and must reproduce the recorded verdict, size and trace.

Lean must accept exactly the kernel-PROVED requests. A Lean timeout is neither agreement nor
disagreement, and counterexamples have no Lean replay; both are counted on their own. Needs
src/baselines/requirements.txt and the Lean project in formal/AnantaFormal.

    OMP_NUM_THREADS=1 python -m experiments.rls_hard.lean_replay \\
        --out experiments/rls_hard/lean_replay.json
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.baselines import BASELINES, Budget, attempt
from src.domains import sos
from src.rls import VERSION, check_request
from src.rls.lean import PROJECT, Verdict, run_requests

RUNS = tuple(Path("experiments/rls_hard") / runs / f"seed{seed}"
             for runs in ("runs", "runs_lemma") for seed in (0, 1, 2))
GENERATOR = "generator"
REPLAYED = ("proof", "gram")
UNRUN = {"statement:": "no statement", "proof:": "no proof", "timeout:": "timeout"}


@dataclass(frozen=True)
class Run:
    directory: Path
    setup: dict
    rows: tuple[dict, ...]

    @classmethod
    def load(cls, directory: Path) -> "Run":
        with (directory / "attempts.jsonl").open() as stream:
            rows = tuple(json.loads(line) for line in stream)
        return cls(directory, json.loads((directory / "setup.json").read_text()), rows)


@dataclass(frozen=True)
class Answer:
    """Evidence for one item from one source, the kernel's result on it, and the runs or
    seeds it stands for."""

    source: str
    item: sos.Item
    evidence: dict | None
    kernel: dict
    runs: tuple[str, ...]
    reproduced: bool | None = None

    def request(self) -> dict:
        return {"version": VERSION, "problem": self.item.problem, "evidence": self.evidence}

    def replayed(self) -> bool:
        return self.evidence is not None and self.evidence["kind"] in REPLAYED


def address(request: dict) -> str:
    return hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":"))
                          .encode()).hexdigest()


def regenerate_items(runs: list[Run]) -> dict[int, list[sos.Item]]:
    """Each seed's items, which must match the split manifest of every run on that seed."""
    by_seed: dict[int, list[sos.Item]] = {}
    for run in runs:
        seed = run.setup["seed"]
        if seed not in by_seed:
            by_seed[seed] = sos.generate(seed, run.setup["per_family"])
        manifest = json.loads((run.directory / f"splits_seed{seed}.json").read_text())
        if sos.manifest(by_seed[seed]) != manifest:
            raise SystemExit(f"the regenerated items of seed {seed} differ from those in "
                             f"{run.directory}; rerun the runs or fix the generator first")
    return by_seed


def generator_answers(by_seed: dict[int, list[sos.Item]]) -> list[Answer]:
    seeds: dict[str, list[str]] = {}
    items: dict[str, sos.Item] = {}
    for seed, seed_items in sorted(by_seed.items()):
        for item in seed_items:
            items[item.id] = item
            seeds.setdefault(item.id, []).append(f"seed{seed}")
    return [Answer(GENERATOR, item, item.evidence,
                   check_request({"version": VERSION, "problem": item.problem,
                                  "evidence": item.evidence}), tuple(seeds[item.id]))
            for item in items.values()]


def baseline_answers(runs: list[Run], items: dict[str, sos.Item]) -> list[Answer]:
    """Each correct answer, regenerated once per baseline and item, against every row it
    stands for: the same verdict, evidence size and trace."""
    rows: dict[tuple[str, str], list[tuple[Run, dict]]] = {}
    for run in runs:
        for row in run.rows:
            if row["correct"]:
                rows.setdefault((row["baseline"], row["item"]), []).append((run, row))
    answers = []
    for (name, identifier), recorded in rows.items():
        item = items[identifier]
        result = attempt(BASELINES[name], item.problem,
                         Budget(recorded[0][0].setup["cap_seconds"]))
        size = len(json.dumps(result.evidence)) if result.evidence else 0
        reproduced = all(result.verdict == row["verdict"] and size == row["evidence_bytes"]
                         and list(result.trace) == row["trace"] for _, row in recorded)
        kernel = {"verdict": result.verdict, "status": result.status, "rule": result.rule}
        answers.append(Answer(name, item, result.evidence, kernel,
                              tuple(row["run"] for _, row in recorded), reproduced))
    return answers


def lean_outcome(verdict: Verdict) -> str:
    if verdict.accepted:
        return "accepted"
    return next((outcome for prefix, outcome in UNRUN.items()
                 if verdict.errors[0].startswith(prefix)), "rejected")


def agreement(kernel_verdict: str, outcome: str | None) -> str:
    if outcome is None:
        return "python only"
    if outcome == "timeout":
        return "timeout"
    return "agree" if (outcome == "accepted") == (kernel_verdict == "PROVED") else "disagree"


def error_head(verdict: Verdict) -> str | None:
    if verdict.accepted:
        return None
    message = verdict.errors[0]
    if message.startswith("line "):
        message = message.split(": ", 1)[1]
    return message.splitlines()[0][:300]


def record(answer: Answer, verdicts: dict[str, Verdict]) -> dict:
    key = address(answer.request()) if answer.replayed() else None
    verdict = verdicts[key] if key else None
    outcome = lean_outcome(verdict) if verdict else None
    entry = {"item": answer.item.id, "family": answer.item.family, "tier": answer.item.tier,
             "knobs": answer.item.knobs, "source": answer.source, "runs": list(answer.runs),
             "evidence": answer.evidence["kind"] if answer.evidence else None, "request": key,
             "kernel": {k: answer.kernel[k] for k in ("verdict", "status", "rule")},
             "lean": outcome, "lean_accepted": verdict.accepted if verdict else None,
             "lean_error": error_head(verdict) if verdict else None,
             "agreement": agreement(answer.kernel["verdict"], outcome)}
    if answer.reproduced is not None:
        entry["reproduced"] = answer.reproduced
    return entry


def tally(entries: list[dict]) -> dict:
    """Counts over answers; `rows` counts the seed items or attempt rows they stand for."""
    return {"answers": len(entries),
            "rows": sum(len(e["runs"]) for e in entries),
            "kernel": dict(Counter(e["kernel"]["verdict"] for e in entries)),
            "lean": dict(Counter(e["lean"] or "not replayed" for e in entries)),
            "agreement": dict(Counter(e["agreement"] for e in entries))}


def summaries(entries: list[dict]) -> dict:
    groups: dict[str, dict[str, list[dict]]] = {}
    for e in entries:
        groups.setdefault(e["family"], {}).setdefault(e["source"], []).append(e)
    by_source: dict[str, list[dict]] = {}
    for e in entries:
        by_source.setdefault(e["source"], []).append(e)
    return {"total": tally(entries),
            "by_source": {s: tally(group) for s, group in sorted(by_source.items())},
            "by_family": {f: {s: tally(group) for s, group in sorted(sources.items())}
                          for f, sources in sorted(groups.items())}}


def lean_setup() -> dict:
    manifest = json.loads((PROJECT / "lake-manifest.json").read_text())
    mathlib = next(p for p in manifest["packages"] if p["name"] == "mathlib")
    return {"toolchain": (PROJECT / "lean-toolchain").read_text().strip(),
            "mathlib": mathlib["rev"]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, nargs="+", default=list(RUNS),
                        help="run directories with setup.json, attempts.jsonl and splits")
    parser.add_argument("--batch", type=int, default=20, help="requests per Lean file")
    parser.add_argument("--jobs", type=int, default=4, help="Lean files checked at a time")
    parser.add_argument("--timeout", type=float, default=1800,
                        help="seconds before a Lean file is killed and counted as a timeout")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--requests", type=Path,
                        help="also write every replayed request as JSON lines (bulky)")
    args = parser.parse_args(argv)
    started = time.monotonic()
    runs = [Run.load(directory) for directory in args.runs]
    by_seed = regenerate_items(runs)
    items = {item.id: item for seed_items in by_seed.values() for item in seed_items}
    answers = [*generator_answers(by_seed), *baseline_answers(runs, items)]
    requests = {address(a.request()): a.request() for a in answers if a.replayed()}
    regenerated = time.monotonic()
    print(f"{len(answers)} answers, {len(requests)} distinct Lean requests", flush=True)
    verdicts = run_requests(requests, batch=args.batch, jobs=args.jobs, timeout=args.timeout)
    finished = time.monotonic()
    entries = [record(a, verdicts) for a in answers]
    report = {
        "claim": "Lean accepts exactly the kernel-PROVED requests",
        "setup": {"runs": [str(d) for d in args.runs], "seeds": sorted(by_seed),
                  "lean": lean_setup(), "lean_requests": len(requests), "batch": args.batch,
                  "jobs": args.jobs, "timeout_seconds": args.timeout,
                  "machine": platform.platform(), "python": platform.python_version(),
                  "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                  "load_average_at_end": os.getloadavg(),
                  "seconds": {"regenerate_and_check": round(regenerated - started, 1),
                              "lean": round(finished - regenerated, 1),
                              "total": round(finished - started, 1)}},
        **summaries(entries),
        "not_reproduced": [e for e in entries if e.get("reproduced") is False],
        "disagreements": [e for e in entries if e["agreement"] == "disagree"],
        "timeouts": [e for e in entries if e["agreement"] == "timeout"],
        "answers": entries,
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    if args.requests:
        with args.requests.open("w") as stream:
            for key, body in requests.items():
                stream.write(json.dumps({"request": key, "body": body}) + "\n")
    print(json.dumps({"total": report["total"], "seconds": report["setup"]["seconds"]}),
          flush=True)
    return 1 if report["disagreements"] or report["not_reproduced"] else 0


if __name__ == "__main__":
    sys.exit(main())
