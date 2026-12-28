"""Python and Lean must agree on every RLS-Hard request (planner item B3).

`collect` takes the items of each run directory. The generator's certificates and every answer
an attempt row records as correct are checked by the RLS kernel. The runs store only an answer's
size, so each answer is regenerated from its problem and must reproduce the recorded verdict,
size and trace. The solvers round differently on other processors, so this step belongs on the
machine that made the runs. Its output holds the requests themselves.

`replay` checks those requests again with the kernel, and with Lean 4 where the evidence is a
proof or a Gram matrix, on any machine. Lean must accept exactly the kernel-PROVED requests. When
Lean dies on a file, each of its requests runs again in a file of its own. A request that still
crashes Lean or times out is neither agreement nor disagreement, unless the kernel refused it for
its size too. Counterexamples have no Lean replay. All are counted on their own.

Needs the baselines extra and the Lean project in formal/AnantaFormal.

    OMP_NUM_THREADS=1 python -m experiments.rls_hard.lean_replay collect \\
        --out experiments/rls_hard/lean_requests.json.gz
    python -m experiments.rls_hard.lean_replay replay experiments/rls_hard/lean_requests.json.gz \\
        --out experiments/rls_hard/lean_replay.json
"""

import argparse
import gzip
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ananta.baselines import BASELINES, Budget, attempt
from ananta.domains import sos
from ananta.rls import VERSION, check_request
from ananta.rls.lean import PROJECT, Verdict, run_requests

RUNS = tuple(Path("experiments/rls_hard") / runs / f"seed{seed}"
             for runs in ("runs", "runs_lemma", "runs_slices") for seed in (0, 1, 2))
GENERATOR = "generator"
REPLAYED = ("proof", "gram")
UNRUN = {"statement:": "no statement", "proof:": "no proof", "timeout:": "timeout",
         "file:": "crashed"}
UNDECIDED = ("timeout", "crashed")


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
    """Each seed's items, which must match the split manifest of every run on that seed. The
    manifest also names the generator's module, which has moved since the first runs."""
    by_seed: dict[int, list[sos.Item]] = {}
    for run in runs:
        seed = run.setup["seed"]
        if seed not in by_seed:
            by_seed[seed] = sos.generate(seed, run.setup["per_family"])
        manifest = json.loads((run.directory / f"splits_seed{seed}.json").read_text())
        if sos.manifest(by_seed[seed]) != manifest | {"generator": sos.__name__}:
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


def agreement(kernel: dict, outcome: str | None) -> str:
    if outcome is None:
        return "python only"
    if outcome in UNDECIDED:
        return "both past their limits" if kernel["status"] == "RESOURCE_LIMIT" else outcome
    return "agree" if (outcome == "accepted") == (kernel["verdict"] == "PROVED") else "disagree"


def error_head(verdict: Verdict) -> str | None:
    if verdict.accepted:
        return None
    message = verdict.errors[0]
    if message.startswith("line "):
        message = message.split(": ", 1)[1]
    return message.splitlines()[0][:300]


def described(answer: Answer) -> dict:
    return {"item": answer.item.id, "family": answer.item.family, "tier": answer.item.tier,
            "knobs": answer.item.knobs, "source": answer.source, "runs": list(answer.runs),
            "evidence": answer.evidence["kind"] if answer.evidence else None,
            "request": address(answer.request()) if answer.replayed() else None,
            "kernel": {k: answer.kernel[k] for k in ("verdict", "status", "rule")},
            "reproduced": answer.reproduced}


def judged(entry: dict, verdicts: dict[str, Verdict]) -> dict:
    verdict = verdicts[entry["request"]] if entry["request"] else None
    outcome = lean_outcome(verdict) if verdict else None
    return {**entry, "lean": outcome, "lean_error": error_head(verdict) if verdict else None,
            "agreement": agreement(entry["kernel"], outcome)}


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


def machine() -> dict:
    return {"machine": platform.platform(), "python": platform.python_version()}


def collect(directories: list[Path], out: Path) -> int:
    runs = [Run.load(directory) for directory in directories]
    by_seed = regenerate_items(runs)
    items = {item.id: item for seed_items in by_seed.values() for item in seed_items}
    answers = [*generator_answers(by_seed), *baseline_answers(runs, items)]
    requests = {address(a.request()): a.request() for a in answers if a.replayed()}
    entries = [described(a) for a in answers]
    text = json.dumps({"runs": [d.as_posix() for d in directories], "seeds": sorted(by_seed),
                       **machine(), "answers": entries, "requests": requests},
                      separators=(",", ":"))
    out.write_bytes(gzip.compress(text.encode(), mtime=0))
    lost = [e["item"] for e in entries if e["reproduced"] is False]
    print(f"{len(answers)} answers, {len(requests)} distinct Lean requests, "
          f"{len(lost)} answers not reproduced", flush=True)
    return 1 if lost else 0


def lean_verdicts(requests: dict[str, dict], **options) -> dict[str, Verdict]:
    verdicts = run_requests(requests, **options)
    crashed = {key: requests[key] for key, verdict in verdicts.items()
               if lean_outcome(verdict) == "crashed"}
    print(f"{len(crashed)} requests were in files on which Lean died", flush=True)
    return verdicts | run_requests(crashed, **{**options, "batch": 1})


def replay(source: Path, out: Path, **options) -> int:
    collected = json.loads(gzip.decompress(source.read_bytes()))
    requests, entries = collected.pop("requests"), collected.pop("answers")
    for key, request in requests.items():
        if address(request) != key:
            raise SystemExit(f"request {key} was altered")
    kernel = {key: check_request(request)["verdict"] for key, request in requests.items()}
    changed = [e["item"] for e in entries
               if e["request"] and kernel[e["request"]] != e["kernel"]["verdict"]]
    if changed:
        raise SystemExit(f"the kernel no longer gives the collected verdict on {changed}")
    started = time.monotonic()
    verdicts = lean_verdicts(requests, **options)
    seconds = round(time.monotonic() - started, 1)
    entries = [judged(entry, verdicts) for entry in entries]
    report = {
        "claim": "Lean accepts exactly the kernel-PROVED requests",
        "collected": collected,
        "setup": {**machine(), "lean": lean_setup(), "lean_requests": len(requests), **options,
                  "seconds": seconds},
        **summaries(entries),
        "not_reproduced": [e for e in entries if e["reproduced"] is False],
        "disagreements": [e for e in entries if e["agreement"] == "disagree"],
        "undecided": [e for e in entries if e["agreement"] in UNDECIDED],
        "answers": entries,
    }
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"total": report["total"], "seconds": seconds}), flush=True)
    return 1 if report["disagreements"] or report["undecided"] else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    first = steps.add_parser("collect")
    first.add_argument("--runs", type=Path, nargs="+", default=list(RUNS),
                       help="run directories with setup.json, attempts.jsonl and splits")
    first.add_argument("--out", type=Path, required=True)
    second = steps.add_parser("replay")
    second.add_argument("requests", type=Path)
    second.add_argument("--batch", type=int, default=20, help="requests per Lean file")
    second.add_argument("--jobs", type=int, default=1, help="Lean files checked at a time")
    second.add_argument("--timeout", type=float, default=1800,
                        help="seconds before a Lean file is killed and counted as a timeout")
    second.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.step == "collect":
        return collect(args.runs, args.out)
    return replay(args.requests, args.out, batch=args.batch, jobs=args.jobs,
                  timeout=args.timeout)


if __name__ == "__main__":
    sys.exit(main())
