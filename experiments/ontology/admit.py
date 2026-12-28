"""Admit the standing ontology: declare the rules, then prove each base form's two lemmas.

Every lemma goes through the RLS kernel and a Lean replay, so this needs the built Lean project
(formal/AnantaFormal/README.md). The log holds no times or paths: the same checkers write the
same bytes. Put the printed snapshot id in `ananta.rls.standing.ANCHOR`.

    python -m experiments.ontology.admit --out src/ananta/rls/standing.jsonl
"""

import argparse
from pathlib import Path

from ananta.domains import sos
from ananta.rls.ontology import LeanReplay, Source, Store
from ananta.rls.rules import RULES


def admit(store: Store) -> None:
    for rule in RULES:
        store.declare(rule)
    for base in sos.BASES.values():
        for lemma in (base.multiplied, base.affine):
            store.prove(lemma.statement, lemma.proof, source=Source.HUMAN, round=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    if out.exists():
        parser.error(f"{out} exists: a log only grows, so write a new one elsewhere")
    store = Store(out, replay=LeanReplay())
    admit(store)
    print(store.freeze())


if __name__ == "__main__":
    main()
