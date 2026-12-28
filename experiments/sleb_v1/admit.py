"""Admit set N's lemmas: the standing ontology once more, then both lemmas of each new form.

Every lemma goes through the RLS kernel and a Lean replay, so this needs the built Lean project
(formal/AnantaFormal/README.md). Put the printed snapshot id in ANCHOR. Only scoring opens the log,
through `view`: training takes `scored.withheld` and `scored.banned`, which never read it.

    python -m experiments.sleb_v1.admit --out experiments/sleb_v1/new_lemmas.jsonl
"""

import argparse
from functools import cache
from pathlib import Path

from ananta.rls.ontology import LeanReplay, Source, Store, View, load
from ananta.sleb import scored
from experiments.ontology import admit as standing

LOG = Path(__file__).with_name("new_lemmas.jsonl")
ANCHOR = "9f0357a40efa6c754d14fed945b19ef6c654813565a15a21e54a9f713f351f0f"


@cache
def view() -> View:
    """The ontology that set N is scored with."""
    return load(LOG, ANCHOR)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    if out.exists():
        parser.error(f"{out} exists: a log only grows, so write a new one elsewhere")
    store = Store(out, replay=LeanReplay())
    standing.admit(store)
    for base, _ in scored.draw():
        for lemma in (base.multiplied, base.affine):
            store.prove(lemma.statement, lemma.proof, source=Source.GENERATOR, round=0)
    print(store.freeze())


if __name__ == "__main__":
    main()
