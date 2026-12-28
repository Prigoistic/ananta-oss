"""What the best list of guesses, fixed without seeing the goal, solves on the S1 items.

    PYTHONPATH=src python experiments/sleb_v0/blind_control.py --out blind_control.json

The control is `ananta.sleb.control`, on the A.affine items of the registered validation set
(`ananta.sleb.scored`): the items the S1 run scores, and among them the ones its stop rule reads.
"""

import argparse
import json
from pathlib import Path

from ananta.sleb import control, scored


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    table = control.table(scored.validation_items()["A.affine"])
    args.out.write_text(json.dumps(table, indent=1) + "\n")
    for name, group in table["groups"].items():
        print(name, json.dumps(group))
    print("gate", json.dumps(table["gate"]))


if __name__ == "__main__":
    main()
