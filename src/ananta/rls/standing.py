"""The standing ontology: the committed rules and lemmas that every run starts from.

`python -m experiments.ontology.admit` writes the log, through the kernel and Lean. ANCHOR names
every rule and lemma in it, so a run that records ANCHOR says what it could use.
"""

from functools import cache
from pathlib import Path

from .ontology import View, load

LOG = Path(__file__).with_name("standing.jsonl")
ANCHOR = "6ff900e37f165b7c681542510138452ca289fc493a65eca17662bd059cc44810"


@cache
def view() -> View:
    return load(LOG, ANCHOR)
