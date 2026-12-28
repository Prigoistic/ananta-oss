"""One run of the lemma matching plan (docs/design/2026-12-28-lemma-matching-plan.md).

    python -m experiments.matching.run --arm P --seed 0 --out experiments/matching/out/P0

Resumes from `--out/checkpoint.pt` if it exists. Writes the record to `--out/result.json` and every
final answer to `--out/answers.jsonl`. `--large` trains S1's size, which the plan allows for arm P
when neither small arm meets M1. `--tokens` is for the pilot. Needs PyTorch.
"""

import argparse
import json
from pathlib import Path

import torch

from ananta.sleb import matching
from ananta.sleb.matcher import SMALL, Settings, run
from ananta.sleb.model import Config


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=matching.ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--tokens", type=int, default=Settings.tokens)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.large and args.arm != "P":
        parser.error("the plan has a larger run of arm P only")
    settings = Settings(arm=args.arm, seed=args.seed, tokens=args.tokens,
                        config=Config() if args.large else SMALL)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    record = run(settings, matching.sets(), args.out, device)
    rows = record.pop("answers")
    (args.out / "answers.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (args.out / "result.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({"tokens_per_second": record["tokens_per_second"], **record["marks"]}))


if __name__ == "__main__":
    main()
