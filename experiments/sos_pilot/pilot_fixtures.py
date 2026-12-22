"""Write the pilot witnesses that the Lean replay test checks, evenly spaced over all 7,756.

Needs NumPy through sos_probe; the tests read only the JSON this writes.
"""

import json
from itertools import islice
from pathlib import Path

from .replay_rls import witnesses
from .sos_probe import QUADRATIC, QUARTIC

COUNT = 250
FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "pilot" / "witnesses.json"


def main():
    everything = list(witnesses())
    stride = max(1, len(everything) // COUNT)
    chosen = [{"target": list(target), "certificate": [list(row) for row in certificate]}
              for target, certificate in islice(everything[::stride], COUNT)]
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    record = {"quadratic_basis": [list(p) for p in QUADRATIC],
              "quartic_basis": [list(p) for p in QUARTIC], "witnesses": chosen}
    FIXTURE.write_text(json.dumps(record, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {len(chosen)} of {len(everything)} pilot witnesses.")


if __name__ == "__main__":
    main()
