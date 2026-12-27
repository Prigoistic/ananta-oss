"""One run of the redesign: train an arm, then score it on the frozen sets K and N.

    python -m experiments.sleb_v1.run --arm T --seed 0 --out experiments/sleb_v1/out/T0

Resumes from `--out/checkpoint.pt` if it exists. Writes the record to `--out/result.json` and every
search behind it to `--out/searches.jsonl`. The defaults are the registered run of the redesign
(docs/design/2026-12-27-phase3-redesign.md, sections 5 to 8); `--tokens` is for the pilot.
"""

import argparse
import json
from pathlib import Path

import torch

from ananta.sleb import data, scored
from ananta.sleb.arms import Settings, run

from . import admit


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=data.ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--tokens", type=int, default=Settings.tokens)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    settings = Settings(arm=args.arm, seed=args.seed, tokens=args.tokens)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    record = run(settings, scored.new(admit.view()), args.out, device)
    record["new_lemmas"] = admit.ANCHOR
    searches = record.pop("searches")
    (args.out / "searches.jsonl").write_text("".join(json.dumps(row) + "\n" for row in searches))
    (args.out / "result.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({"tokens_per_second": record["tokens_per_second"], **record["final"]}))


if __name__ == "__main__":
    main()
