"""RLS-Hard: seeded generators for tiers A-E whose ground truth the RLS kernel checks.

Every item pairs a statement with evidence and the kernel result that evidence must produce:
PROVED through a known certificate, REFUTED through an exact counterexample, or a named
rejection for a deliberately broken proof tree.
"""

import copy
import hashlib
import json
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType

from ananta.rls import VERSION, check_request, lemma_id

from .algebra import (
    Poly,
    add,
    add_node,
    cancel_node,
    compose,
    const,
    const_node,
    encode,
    evaluate,
    gram_node,
    lemma_node,
    linear,
    monomials,
    mul,
    mul_node,
    nullspace,
    power,
    problem,
    scale,
    scale_node,
    sq,
    squares_node,
    var,
)

MAX_TARGET_TERMS = 256
HOMOGENEOUS = ("u", "v", "w")
AFFINE = ("a", "b")

FORMS: dict[str, Poly] = {
    "motzkin": {(4, 2, 0): Fraction(1), (2, 4, 0): Fraction(1), (0, 0, 6): Fraction(1),
                (2, 2, 2): Fraction(-3)},
    "choilam": {(4, 2, 0): Fraction(1), (0, 4, 2): Fraction(1), (2, 0, 4): Fraction(1),
                (2, 2, 2): Fraction(-3)},
    "robinson": {(6, 0, 0): Fraction(1), (0, 6, 0): Fraction(1), (0, 0, 6): Fraction(1),
                 (4, 2, 0): Fraction(-1), (2, 4, 0): Fraction(-1), (4, 0, 2): Fraction(-1),
                 (2, 0, 4): Fraction(-1), (0, 4, 2): Fraction(-1), (0, 2, 4): Fraction(-1),
                 (2, 2, 2): Fraction(3)},
}
TRAIN_FORMS = ("motzkin", "choilam")
EPS_STAR = {"motzkin": Fraction(1006, 100000), "choilam": Fraction(2951, 100000)}
CORRUPTIONS = ("coefficient", "strictness", "lemma_id", "arity", "negative_weight", "not_psd",
               "unknown_lemma", "budget")
HELD_OUT_FAMILIES = ("C.robinson_proj", "C.robinson_affine", "C.planted_sparse")
KNOB_HOLDOUT = ("vars", 4)


class Reject(Exception):
    """A random draw that violates a size or shape constraint; draw again."""


@dataclass(frozen=True)
class Item:
    tier: str
    family: str
    knobs: dict
    problem: dict
    evidence: dict
    expect: dict
    id: str = field(init=False, compare=False)

    def __post_init__(self):
        content = json.dumps([self.family, self.knobs, self.problem, self.evidence, self.expect],
                             sort_keys=True, separators=(",", ":"))
        object.__setattr__(self, "id", hashlib.sha256(content.encode()).hexdigest()[:20])

    def record(self) -> dict:
        return {"id": self.id, "tier": self.tier, "family": self.family, "knobs": self.knobs,
                "problem": self.problem, "evidence": self.evidence, "expect": self.expect}

    @classmethod
    def parse(cls, record: dict) -> "Item":
        item = cls(record["tier"], record["family"], record["knobs"], record["problem"],
                   record["evidence"], record["expect"])
        if "id" in record and record["id"] != item.id:
            raise ValueError(f"item id {record['id']} does not match its content {item.id}")
        return item


def verify(item: Item) -> bool:
    """Re-run the kernel on the item's evidence and compare with its recorded result."""
    result = check_request({"version": VERSION, "problem": item.problem,
                            "evidence": item.evidence})
    return all(result.get(key) == value for key, value in item.expect.items())


PROVED = {"verdict": "PROVED", "status": "CHECKED"}
REFUTED = {"verdict": "REFUTED", "status": "CHECKED", "rule": "target.negative_at_point"}


def _names(arity: int) -> list[str]:
    return [f"x{i}" for i in range(arity)]


GRAMS = json.loads(Path(__file__).with_name("multiplier_grams.json").read_text())


@dataclass(frozen=True)
class Lemma:
    statement: dict
    proof: dict

    @property
    def id(self) -> str:
        return lemma_id(self.statement)

    def record(self) -> dict:
        """A record of its own: an edit to it reaches neither the lemma nor another record."""
        return {"id": self.id, "statement": copy.deepcopy(self.statement),
                "proof": copy.deepcopy(self.proof)}


def dehomogenized(form: Poly) -> Poly:
    return compose(form, [var(0, 2), var(1, 2), const(1, 2)], 2)


@dataclass(frozen=True)
class Base:
    """A nonnegative ternary sextic f with the two lemmas that state it: `multiplied` is
    (u^2 + v^2 + w^2) * f(u, v, w) >= 0 and `affine` is f(a, b, 1) >= 0."""

    form: Poly
    multiplied: Lemma
    affine: Lemma

    @classmethod
    def from_gram(cls, form: Poly, basis: list[tuple[int, ...]],
                  gram: list[list[Fraction]]) -> "Base":
        """Prove the multiplied lemma by the rational Gram matrix `gram` over `basis`, and the
        affine lemma from it by cancelling the strict multiplier 1 + a^2 + b^2."""
        sphere = add(*(power(var(i, 3), 2, 3) for i in range(3)))
        multiplied = Lemma(problem(HOMOGENEOUS, mul(sphere, form)), gram_node(basis, gram))
        a, b = var(0, 2), var(1, 2)
        multiplier = add_node(const_node(1), sq(a), sq(b))
        lifted = lemma_node(multiplied.id, {"u": a, "v": b, "w": const(1, 2)})
        flat = dehomogenized(form)
        return cls(form, multiplied,
                   Lemma(problem(AFFINE, flat), cancel_node(multiplier, lifted, flat)))


def _stored(name: str) -> Base:
    data = GRAMS[name]
    basis = [tuple(b) for b in data["basis"]]
    gram = [[Fraction(*x) for x in row] for row in data["gram"]]
    return Base.from_gram(FORMS[name], basis, gram)


BASES: Mapping[str, Base] = MappingProxyType({name: _stored(name) for name in FORMS})


def _lemmas(*bases: Base) -> list[dict]:
    seen, records = set(), []
    for base in bases:
        for lemma in (base.multiplied, base.affine):
            if lemma.id not in seen:
                seen.add(lemma.id)
                records.append(lemma.record())
    return records


def _proof(lemmas: list[dict], tree: dict) -> dict:
    return {"kind": "proof", "lemmas": lemmas, "tree": tree}


def _checked(poly: Poly) -> Poly:
    if not poly:
        raise Reject("a zero target")
    if len(poly) > MAX_TARGET_TERMS:
        raise Reject(f"{len(poly)} target terms")
    return poly


def _small(rng: random.Random, height: int) -> int:
    return rng.randint(-height, height)


def _affine_map(rng: random.Random, arity: int, height: int, support: int) -> list[Poly]:
    """Two affine forms whose linear parts have rank 2 and at most `support` variables each."""
    rows = []
    for _ in range(2):
        chosen = rng.sample(range(arity), min(support, arity))
        coefficients = [0] * (arity + 1)
        for i in chosen:
            coefficients[i] = _small(rng, height) or 1
        coefficients[arity] = _small(rng, height)
        rows.append(coefficients)
    if not any(rows[0][i] * rows[1][j] - rows[0][j] * rows[1][i]
               for i in range(arity) for j in range(i + 1, arity)):
        raise Reject("rank-deficient affine map")
    return [linear(row, arity) for row in rows]


def _affine_image(rng, base, arity, height, support):
    image = _affine_map(rng, arity, height, support)
    target = _checked(compose(dehomogenized(base.form), image, arity))
    tree = lemma_node(base.affine.id, dict(zip(AFFINE, image, strict=True)))
    return target, tree, image


def _unit_triangular(rng: random.Random, height: int) -> list[list[int]]:
    matrix = [[int(i == j) for j in range(3)] for i in range(3)]
    for i in range(3):
        for j in range(3):
            if i != j:
                matrix[i][j] = _small(rng, height)
    determinant = (matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
                   - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
                   + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0]))
    if not determinant:
        raise Reject("singular matrix")
    return matrix


def _projective_image(rng, base, height):
    """f(A (x0, x1, 1)) via cancel by |A (x0, x1, 1)|^2, written strictly through exact LDL."""
    matrix = _unit_triangular(rng, height)
    forms = [linear(row, 2) for row in matrix]
    target = _checked(compose(base.form, forms, 2))
    gram = [[Fraction(sum(matrix[k][i] * matrix[k][j] for k in range(3))) for j in range(3)]
            for i in range(3)]
    multiplier = squares_node([(1, 0), (0, 1), (0, 0)], gram)
    lifted = lemma_node(base.multiplied.id, dict(zip(HOMOGENEOUS, forms, strict=True)))
    tree = cancel_node(multiplier, lifted, target)
    return target, _proof([base.multiplied.record()], tree)


def _rational(rng: random.Random, height: int, denominators) -> Fraction:
    return Fraction(_small(rng, height), rng.choice(denominators))


Builder = Callable[[random.Random, dict, Mapping[str, Base]], tuple[dict, dict, dict]]


def _proj(rng, knobs, bases):
    target, evidence = _projective_image(rng, bases[knobs["base"]], knobs["height"])
    return problem(_names(2), target), evidence, PROVED


def _affine(rng, knobs, bases):
    n, base = knobs["vars"], bases[knobs["base"]]
    target, tree, _ = _affine_image(rng, base, n, knobs["height"], knobs["support"])
    return problem(_names(n), target), _proof(_lemmas(base), tree), PROVED


def _sum(rng, knobs, bases):
    n, used = knobs["vars"], [bases[name] for name in knobs["bases"]]
    parts = [_affine_image(rng, base, n, knobs["height"], 2) for base in used]
    target = _checked(add(*(p[0] for p in parts)))
    tree = add_node(*(p[1] for p in parts))
    return problem(_names(n), target), _proof(_lemmas(*used), tree), PROVED


def _product(rng, knobs, bases):
    n, base = knobs["vars"], bases[knobs["base"]]
    image, tree, _ = _affine_image(rng, base, n, knobs["height"], 2)
    line = linear([_small(rng, knobs["height"]) for _ in range(n + 1)], n)
    if not line:
        raise Reject("zero factor")
    factor = add(const(1, n), mul(line, line))
    target = _checked(mul(image, factor))
    tree = mul_node(tree, add_node(const_node(1), sq(line)))
    return problem(_names(n), target), _proof(_lemmas(base), tree), PROVED


def _substitution(rng, knobs, bases):
    n, base = knobs["vars"], bases[knobs["base"]]
    quadratic = [m for m in monomials(n, 2) if sum(m) == 2]
    maps = []
    for _ in range(2):
        chosen = rng.sample(quadratic, 2)
        maps.append(add(*(scale({m: Fraction(1)}, _small(rng, 2) or 1) for m in chosen),
                        const(_small(rng, 1), n)))
    target = _checked(compose(dehomogenized(base.form), maps, n))
    tree = lemma_node(base.affine.id, dict(zip(AFFINE, maps, strict=True)))
    return problem(_names(n), target), _proof(_lemmas(base), tree), PROVED


def _planted(rng, n, half, rank, support, coefficient):
    basis = monomials(n, half)
    squares = []
    for _ in range(rank):
        chosen = rng.sample(basis, min(support, len(basis)))
        q = {m: coefficient(rng) for m in chosen}
        q = {m: c for m, c in q.items() if c}
        if not q:
            raise Reject("zero square")
        squares.append(q)
    return squares


def _sum_of_squares(n, squares, weights):
    target = _checked(add(*(scale(mul(q, q), w) for q, w in zip(squares, weights, strict=True))))
    tree = add_node(*(scale_node(w, sq(q)) for q, w in zip(squares, weights, strict=True)))
    return problem(_names(n), target), _proof([], tree), PROVED


def _planted_sparse(rng, knobs, bases):
    n, half = knobs["vars"], knobs["degree"] // 2
    squares = _planted(rng, n, half, knobs["rank"], 3, lambda r: _small(r, 3))
    return _sum_of_squares(n, squares, [1] * len(squares))


def _near_boundary(rng, knobs, bases):
    base = bases[knobs["base"]]
    eps = Fraction(knobs["eps"])
    image = _affine_map(rng, 2, knobs["height"], 2) if knobs["height"] else [var(0, 2),
                                                                              var(1, 2)]
    sextic = add_node(const_node(1), *(sq(power(t, 3, 2)) for t in image))
    target = _checked(add(compose(dehomogenized(base.form), image, 2),
                          scale(add(const(1, 2), *(power(t, 6, 2) for t in image)), eps)))
    tree = add_node(lemma_node(base.affine.id, dict(zip(AFFINE, image, strict=True))),
                    scale_node(eps, sextic))
    return problem(_names(2), target), _proof(_lemmas(base), tree), PROVED


def _rational_weights(rng, knobs, bases):
    n, half = knobs["vars"], knobs["degree"] // 2
    squares = _planted(rng, n, half, knobs["rank"], len(monomials(n, half)),
                       lambda r: _rational(r, 3, (1, 2, 3, 5, 7)))
    weights = [Fraction(rng.randint(1, 9), rng.choice((3, 7, 11, 13, 17, 19, 23)))
               for _ in squares]
    return _sum_of_squares(n, squares, weights)


def _zeros(rng, n, count):
    return [tuple(Fraction(rng.randint(-2, 2), rng.choice((1, 2))) for _ in range(n))
            for _ in range(count)]


def _vanishing_squares(rng, n, half, rank, zeros):
    basis = monomials(n, half)
    rows = [[evaluate({m: Fraction(1)}, z) for m in basis] for z in zeros]
    kernel = nullspace(rows, len(basis))
    if len(kernel) < rank:
        raise Reject("too few polynomials vanish on the zeros")
    squares = []
    for _ in range(rank):
        weights = [rng.randint(-2, 2) for _ in kernel]
        vector = [sum(w * k[i] for w, k in zip(weights, kernel, strict=True))
                  for i in range(len(basis))]
        q = {m: c for m, c in zip(basis, vector, strict=True) if c}
        if not q:
            raise Reject("zero square")
        squares.append(q)
    return squares


def _real_zeros(rng, knobs, bases):
    n, half = knobs["vars"], knobs["degree"] // 2
    zeros = _zeros(rng, n, knobs["zeros"])
    if len(set(zeros)) < len(zeros):
        raise Reject("repeated zero")
    squares = _vanishing_squares(rng, n, half, knobs["rank"], zeros)
    knobs["zeros_at"] = [[str(x) for x in z] for z in zeros]
    return _sum_of_squares(n, squares, [1] * len(squares))


def _bump(n: int) -> Poly:
    return add(const(1, n), *(power(var(i, n), 2, n) for i in range(n)))


def _preimage(image: list[Poly], n: int, value) -> tuple[Fraction, ...]:
    """A rational x with image(x) = value, setting all but two variables to zero."""
    rows = [[t.get(tuple(int(i == j) for i in range(n)), Fraction(0)) for j in range(n)]
            for t in image]
    offsets = [t.get((0,) * n, Fraction(0)) for t in image]
    for i in range(n):
        for j in range(i + 1, n):
            det = rows[0][i] * rows[1][j] - rows[0][j] * rows[1][i]
            if det:
                r0, r1 = value[0] - offsets[0], value[1] - offsets[1]
                point = [Fraction(0)] * n
                point[i] = (r0 * rows[1][j] - r1 * rows[0][j]) / det
                point[j] = (rows[0][i] * r1 - rows[1][i] * r0) / det
                return tuple(point)
    raise Reject("no preimage")


def _false_shift(rng, knobs, bases):
    n, delta = knobs["vars"], Fraction(knobs["delta"])
    if knobs["source"] == "affine":
        target, _, image = _affine_image(rng, bases[knobs["base"]], n, knobs["height"], 2)
        point = _preimage(image, n, (1, 1))
    else:
        zeros = _zeros(rng, n, 1)
        squares = _vanishing_squares(rng, n, 2, n + 1, zeros)
        target, point = add(*(mul(q, q) for q in squares)), zeros[0]
    if evaluate(target, point) != 0:
        raise Reject("planted zero is not a zero")
    false = _checked(add(target, scale(_bump(n), -delta)))
    witness = {name: encode(x) for name, x in zip(_names(n), point, strict=True)}
    return problem(_names(n), false), {"kind": "counterexample", "point": witness}, REFUTED


def _corrupt(rng, kind, bases):
    """A valid multiplier proof with one deliberate flaw, and the rejection it must earn."""
    base = bases[rng.choice(TRAIN_FORMS)]
    if kind == "strictness":
        target, evidence = _projective_image(rng, base, 1)
        cancel = evidence["tree"]
        cancel["multiplier"]["of"] = [n for n in cancel["multiplier"]["of"]
                                      if n["rule"] != "const"]
        return problem(_names(2), target), evidence, {
            "verdict": "UNKNOWN", "status": "INVALID", "rule": "proof.multiplier_not_strict"}
    n = 3
    target, tree, image = _affine_image(rng, base, n, 2, 2)
    evidence = copy.deepcopy(_proof(_lemmas(base), tree))
    invalid = {"verdict": "UNKNOWN", "status": "INVALID"}
    if kind == "coefficient":
        power_ = rng.choice(sorted(target))
        target = {**target, power_: target[power_] + Fraction(1, 1000)}
        return problem(_names(n), target), evidence, {**invalid, "rule": "proof.identity_mismatch"}
    if kind == "lemma_id":
        evidence["lemmas"][1]["id"] = evidence["lemmas"][0]["id"]
        return problem(_names(n), target), evidence, {
            "verdict": "UNKNOWN", "status": "MALFORMED", "rule": "request.format"}
    if kind == "arity":
        del evidence["tree"]["map"]["b"]
        return problem(_names(n), target), evidence, {**invalid, "rule": "proof.bad_substitution"}
    if kind == "negative_weight":
        evidence["tree"] = add_node(tree, scale_node(-1, sq(var(0, n))))
        return problem(_names(n), target), evidence, {**invalid, "rule": "proof.negative_weight"}
    if kind == "not_psd":
        matrix = evidence["lemmas"][0]["proof"]["matrix"]
        matrix[0][0] = [-1, 1]
        return problem(_names(n), target), evidence, {**invalid, "rule": "gram.not_psd"}
    if kind == "unknown_lemma":
        evidence["lemmas"] = evidence["lemmas"][:1]
        return problem(_names(n), target), evidence, {**invalid, "rule": "proof.unknown_lemma"}
    if kind == "budget":
        dense = power(add(const(1, n), *(var(i, n) for i in range(n))), 4, n)
        blowup = mul_node(*(sq(dense) for _ in range(12)))
        evidence["tree"] = add_node(tree, scale_node(0, blowup))
        return problem(_names(n), target), evidence, {
            "verdict": "UNKNOWN", "status": "RESOURCE_LIMIT", "rule": "request.limit"}
    raise ValueError(f"unknown corruption {kind}")


def _broken(rng, knobs, bases):
    return _corrupt(rng, knobs["corruption"], bases)


def _grid(**axes) -> list[dict]:
    grid = [{}]
    for key, values in axes.items():
        grid = [{**g, key: v} for g in grid for v in values]
    return grid


def _eps_grid() -> list[dict]:
    grid = []
    for base, star in EPS_STAR.items():
        for ratio in (Fraction(1, 2), Fraction(9, 10), Fraction(11, 10), Fraction(2),
                      Fraction(8)):
            eps = Fraction(round(star * ratio * 997), 997)
            grid += [{"base": base, "eps": f"{eps.numerator}/{eps.denominator}",
                      "eps_ratio": float(ratio), "height": h} for h in (0, 1, 2)]
    return grid


@dataclass(frozen=True)
class Family:
    tier: str
    build: Builder
    knobs: list[dict]


FAMILIES: dict[str, Family] = {
    "A.proj": Family("A", _proj, _grid(base=TRAIN_FORMS, height=[0, 1, 2, 3])),
    "A.affine": Family("A", _affine, _grid(base=TRAIN_FORMS, vars=[2, 3, 4, 5], height=[1, 2],
                                           support=[2])),
    "B.sum": Family("B", _sum, _grid(bases=[["motzkin", "choilam"], ["motzkin", "motzkin"],
                                            ["choilam", "motzkin", "choilam"]],
                                     vars=[2, 3, 4], height=[1, 2])),
    "B.product": Family("B", _product, _grid(base=TRAIN_FORMS, vars=[2, 3], height=[1, 2])),
    "B.substitution": Family("B", _substitution, _grid(base=TRAIN_FORMS, vars=[2, 3])),
    "C.robinson_proj": Family("C", _proj, _grid(base=["robinson"], height=[0, 1, 2, 3])),
    "C.robinson_affine": Family("C", _affine, _grid(base=["robinson"], vars=[2, 3, 4],
                                                    height=[1, 2], support=[2])),
    "C.planted_sparse": Family("C", _planted_sparse, _grid(vars=[6, 7, 8], degree=[6, 8],
                                                           rank=[4, 6])),
    "D.near_boundary": Family("D", _near_boundary, _eps_grid()),
    "D.rational_weights": Family("D", _rational_weights, _grid(vars=[2, 3], degree=[4, 6],
                                                               rank=[2, 3])),
    "D.real_zeros": Family("D", _real_zeros, _grid(vars=[2, 3], degree=[4, 6], zeros=[1, 2, 3],
                                                   rank=[2, 3])),
    "E.false_shift": Family("E", _false_shift, _grid(
        source=["affine"], base=TRAIN_FORMS, vars=[2, 3], height=[1, 2],
        delta=["1/10", "1/1000", "1/100000"]) + _grid(
        source=["planted"], vars=[2, 3], delta=["1/10", "1/1000", "1/100000"])),
    "E.broken": Family("E", _broken, _grid(corruption=list(CORRUPTIONS))),
}


def build(family: str, rng: random.Random, knobs: dict,
          bases: Mapping[str, Base] = BASES) -> tuple[dict, dict, dict]:
    """One item's (problem, evidence, expect) for a knob set of `family`, with the knob set's
    base names looked up in `bases`. Raises Reject for a draw to make again. D.real_zeros
    records its zeros in `knobs`."""
    return FAMILIES[family].build(rng, knobs, bases)


MAX_DRAWS = 64


def _draw(name: str, family: Family, seed: int, index: int) -> Item:
    knobs = dict(family.knobs[index % len(family.knobs)])
    for attempt in range(MAX_DRAWS):
        rng = random.Random(f"{name}:{seed}:{index}:{attempt}")
        try:
            statement, evidence, expect = build(name, rng, knobs)
        except Reject:
            continue
        item = Item(family.tier, name, knobs, statement, evidence, expect)
        if not verify(item):
            raise AssertionError(f"{name} produced an item the kernel does not confirm: {knobs}")
        return item
    raise RuntimeError(f"{name} rejected {MAX_DRAWS} draws for knobs {knobs}")


def generate(seed: int, per_family: int, families=None) -> list[Item]:
    """`per_family` distinct, kernel-confirmed items from each family, cycling its knob grid."""
    shuffled = {name: random.Random(f"{name}:{seed}:order").sample(f.knobs, len(f.knobs))
                for name, f in FAMILIES.items()}
    items = []
    for name in families or FAMILIES:
        family = FAMILIES[name]
        family = Family(family.tier, family.build, shuffled[name])
        seen: set[str] = set()
        index = 0
        while len(seen) < per_family and index < per_family * 4:
            item = _draw(name, family, seed, index)
            index += 1
            if item.id not in seen:
                seen.add(item.id)
                items.append(item)
    return items


def _part(family: str, knobs: dict) -> str:
    knob, threshold = KNOB_HOLDOUT
    if family in HELD_OUT_FAMILIES:
        return "test_family"
    return "test_knob" if knobs.get(knob, 0) >= threshold else "train"


def train_knobs(family: str) -> list[dict]:
    """The knob sets of `family` whose items `split` keeps in train."""
    return [dict(knobs) for knobs in FAMILIES[family].knobs if _part(family, knobs) == "train"]


def split(items: list[Item]) -> dict[str, list[Item]]:
    """Hold out whole families, then the upper range of the size knob within the rest."""
    parts: dict[str, list[Item]] = {"train": [], "test_knob": [], "test_family": []}
    for item in items:
        parts[_part(item.family, item.knobs)].append(item)
    return parts


def manifest(items: list[Item]) -> dict:
    """Split membership with a content hash per split; any edit to any item changes it."""
    out = {"generator": __name__, "held_out_families": list(HELD_OUT_FAMILIES),
           "knob_holdout": {"knob": KNOB_HOLDOUT[0], "at_least": KNOB_HOLDOUT[1]}, "splits": {}}
    for name, part in split(items).items():
        ids = sorted(i.id for i in part)
        out["splits"][name] = {
            "count": len(ids),
            "families": sorted({i.family for i in part}),
            "sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
            "ids": ids,
        }
    return out

