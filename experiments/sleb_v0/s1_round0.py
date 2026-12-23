"""S1: round-0 imitation, then the stop rule on held-in A.affine items.

    PYTHONPATH=src python experiments/sleb_v0/s1_round0.py --out experiments/sleb_v0/out/s1

Trains the default model on fresh kernel-checked examples until the token budget is spent,
resuming from `--out/checkpoint.pt` if it exists. It writes the record to `--out/result.json`
and every search behind the record's rates to `--out/searches.jsonl`. Progress goes to
`--out/progress.jsonl`. The defaults are the registered run of the S1 plan
(docs/design/2026-12-23-phase3-s1-plan.md, section 6).
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from ananta.sleb.round0 import Settings, run


def main():
    registered = Settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=registered.tokens)
    parser.add_argument("--validate-every", type=int, default=registered.validate_every)
    args = parser.parse_args()
    settings = replace(registered, tokens=args.tokens, validate_every=args.validate_every)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    record = run(settings, args.out, device)
    searches = record.pop("searches")
    (args.out / "searches.jsonl").write_text("".join(json.dumps(row) + "\n" for row in searches))
    (args.out / "result.json").write_text(json.dumps(record, indent=1) + "\n")
    rule = record["stop_rule"]
    print(json.dumps({"tokens": record["tokens"], "tokens_per_second": record["tokens_per_second"],
                      "final_loss": record["curve"][-1]["loss"], **rule}))


if __name__ == "__main__":
    main()
