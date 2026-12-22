"""Can a classical solver read an item's lemma substitution off its top-degree form?

Tiers A-C state lemma applications: a base form composed with an affine or quadratic map.
For each item, factor the target's top-degree homogeneous part over Q and test whether the
map's top-degree parts, or for Robinson their sum and difference, are among the factors.
Needs the baselines extra: pip install -e '.[baselines]'.

    python -m experiments.rls_hard.lemma_factor_probe \\
        --out experiments/rls_hard/lemma_factor_probe.json
"""

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import sympy as sp

from ananta.domains import sos

FAMILIES = ("A.proj", "A.affine", "B.sum", "B.product", "B.substitution", "C.robinson_proj",
            "C.robinson_affine", "D.near_boundary")


def polynomial(terms, symbols) -> sp.Poly:
    return sp.Poly.from_dict({tuple(p): sp.Rational(*c) for p, c in terms}, *symbols,
                             domain="QQ")


def leading_form(poly: sp.Poly) -> sp.Poly:
    degree = poly.total_degree()
    return sp.Poly.from_dict({m: c for m, c in poly.as_dict().items() if sum(m) == degree},
                             *poly.gens, domain="QQ")


def key(poly: sp.Poly) -> tuple:
    """The polynomial up to a nonzero rational factor."""
    primitive = poly.clear_denoms()[1].primitive()[1]
    return tuple(sorted((primitive if primitive.LC() > 0 else -primitive).as_dict().items()))


def lemma_maps(node):
    """The variable maps of every application of a dehomogenized base-form lemma."""
    if isinstance(node, dict):
        if node.get("rule") == "lemma" and set(node["map"]) == set(sos.AFFINE):
            yield node["map"]
        for value in node.values():
            yield from lemma_maps(value)
    elif isinstance(node, list):
        for value in node:
            yield from lemma_maps(value)


def probe(item: sos.Item) -> tuple[str, float, str]:
    symbols = sp.symbols(item.problem["variables"])
    started = time.perf_counter()
    head = leading_form(polynomial(item.problem["terms"], symbols))
    factors = sp.factor_list(head.as_expr(), *symbols)[1]
    seconds = time.perf_counter() - started
    found = {key(sp.Poly(f, *symbols)) for f, _ in factors}
    degrees = sorted((sp.Poly(f, *symbols).total_degree(), m) for f, m in factors)
    signature = " ".join(f"{degree}^{multiplicity}" for degree, multiplicity in degrees)
    maps = list(lemma_maps(item.evidence["tree"]))
    if not maps:
        return "no affine-lemma map", seconds, signature
    for mapping in maps:
        a, b = (leading_form(polynomial(mapping[name], symbols)) for name in sos.AFFINE)
        if not ({key(a), key(b)} <= found or {key(a + b), key(a - b)} <= found):
            return "not readable", seconds, signature
    return "readable", seconds, signature


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--per-family", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    outcomes: dict[str, Counter] = {f: Counter() for f in FAMILIES}
    signatures: dict[str, Counter] = {f: Counter() for f in FAMILIES}
    seconds: dict[str, list[float]] = {f: [] for f in FAMILIES}
    for seed in args.seeds:
        for item in sos.generate(seed, args.per_family, families=FAMILIES):
            outcome, elapsed, signature = probe(item)
            outcomes[item.family][outcome] += 1
            signatures[item.family][signature] += 1
            seconds[item.family].append(elapsed)
    report = {"seeds": args.seeds, "per_family": args.per_family, "families": {
        family: {"outcomes": dict(outcomes[family]),
                 "factor_seconds": {"median": statistics.median(seconds[family]),
                                    "max": max(seconds[family])},
                 "leading_form_factors": dict(signatures[family].most_common())}
        for family in FAMILIES}}
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    for family, entry in report["families"].items():
        slowest = entry["factor_seconds"]["max"] * 1000
        print(f"{family:18} {entry['outcomes']}  max {slowest:.0f} ms")


if __name__ == "__main__":
    main()
