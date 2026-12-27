# RLS: the exact nonnegativity kernel

Reference for the Recursive Logic Subsystem in [`src/ananta/rls/`](../src/ananta/rls/). The [README](../README.md) gives the overview.

RLS checks claims that a polynomial with rational coefficients is nonnegative for **all real assignments**. Every request and response carries the protocol version `ananta.rls.v2`. It needs Python 3.11 or later and nothing outside the standard library, so `pip install -e .` installs no dependencies.

## Requests

A request contains one frozen problem and one piece of evidence. There are five evidence kinds:

| `kind` | Fields | Decides |
| --- | --- | --- |
| `counterexample` | `point` | **REFUTED** if the polynomial is negative at the rational point |
| `sos` | `squares` | **PROVED** if the weighted sum of squares equals the polynomial exactly |
| `gram` | `basis`, `matrix` | **PROVED** if the polynomial equals `zᵀQz` for the monomial basis `z` and a symmetric rational matrix `Q` that is positive semidefinite |
| `partial` | `squares`, `remaining`, `probes` | Never decides by itself unless the identity is already exact; reports whether an append-only branch is `blocked` |
| `proof` | `lemmas`, `tree` | **PROVED** if the proof tree concludes exactly the goal |

A proof tree is built from seven rules. Each node concludes `p ≥ 0` for every real assignment, or `p > 0` when the node is strict:

| Rule | Fields | Concludes |
| --- | --- | --- |
| `sq` | `factor` | `factor² ≥ 0` |
| `const` | `value` | `c ≥ 0` for a nonnegative rational `c`, strict when `c > 0` |
| `scale` | `weight`, `of` | `w·p ≥ 0` for `w ≥ 0` |
| `add` | `of` (nonempty list) | the sum, strict if any child is strict |
| `mul` | `of` (nonempty list) | the product, strict if all children are strict |
| `lemma` | `id`, `map` | an earlier lemma with its variables replaced by polynomials |
| `cancel` | `multiplier`, `of`, `quotient` | `q ≥ 0` when the multiplier `m > 0` is strict and `of` concludes exactly `m·q` |

Lemmas are content-addressed. A lemma's `id` is the SHA-256 of its canonical statement, which `lemma_id(problem)` returns. Each lemma in a request carries `{"id", "statement", "proof"}`, and its proof is checked in the same request before anything can cite it. A lemma can only cite earlier lemmas. A proved result lists the lemma ids it depends on, transitively, in `dependencies`.

This proof shows $x^2-2x+3=(x-1)^2+2 \ge 0$:

```sh
python -m ananta.rls <<'JSON'
{
  "version": "ananta.rls.v2",
  "problem": {
    "kind": "forall_real_nonnegative",
    "variables": ["x"],
    "terms": [[[2], [1, 1]], [[1], [-2, 1]], [[0], [3, 1]]]
  },
  "evidence": {
    "kind": "proof",
    "lemmas": [],
    "tree": {"rule": "add", "of": [
      {"rule": "sq", "factor": [[[1], [1, 1]], [[0], [-1, 1]]]},
      {"rule": "const", "value": [2, 1]}
    ]}
  }
}
JSON
# {"dependencies": [], "rule": "proof.exact_identity", "status": "CHECKED", "verdict": "PROVED", "version": "ananta.rls.v2"}
```

Each term is an exponent vector in variable order plus a rational `[numerator, positive_denominator]`. Use integers only. The empty list of terms is zero. RLS rejects duplicate powers, unknown or missing fields, floats, negative exponents, negative weights and duplicate JSON keys. Freeze the problem before asking a model for evidence, and store the original request with the result. The verdict applies only to the supplied statement.

## Python API

The same checks are available from Python:

```python
from ananta.rls import (check_candidate, check_counterexample, check_gram, check_proof,
                        inspect_partial, lemma_id)

goal = {"kind": "forall_real_nonnegative", "variables": ["x"], "terms": [[[2], [1, 1]]]}
x_squared = {"weight": [1, 1], "terms": [[[1], [1, 1]]]}
assert check_candidate(goal, [x_squared])["verdict"] == "PROVED"

point = {"x": [-1, 2]}
linear = dict(goal, terms=[[[1], [1, 1]]])
assert check_counterexample(linear, point)["verdict"] == "REFUTED"

overshoot = dict(x_squared, weight=[2, 1])
step = inspect_partial(goal, [overshoot], remaining=1, probes=[point])
assert step["blocked"] and step["verdict"] == "UNKNOWN"

# AM-GM as a lemma a^2 - 2ab + b^2 >= 0, instantiated at a = x^2, b = y^2.
amgm = {"kind": "forall_real_nonnegative", "variables": ["a", "b"],
        "terms": [[[2, 0], [1, 1]], [[1, 1], [-2, 1]], [[0, 2], [1, 1]]]}
lemma = {"id": lemma_id(amgm), "statement": amgm,
         "proof": {"rule": "sq", "factor": [[[1, 0], [1, 1]], [[0, 1], [-1, 1]]]}}
quartic = {"kind": "forall_real_nonnegative", "variables": ["x", "y"],
           "terms": [[[4, 0], [1, 1]], [[2, 2], [-2, 1]], [[0, 4], [1, 1]]]}
use = {"rule": "lemma", "id": lemma["id"],
       "map": {"a": [[[2, 0], [1, 1]]], "b": [[[0, 2], [1, 1]]]}}
result = check_proof(quartic, use, [lemma])
assert result["verdict"] == "PROVED" and result["dependencies"] == [lemma["id"]]

# Gram evidence: x^2 - 2x + 3 = z^T Q z with z = (x, 1).
quadratic = dict(goal, terms=[[[2], [1, 1]], [[1], [-2, 1]], [[0], [3, 1]]])
gram = [[[1, 1], [-1, 1]], [[-1, 1], [3, 1]]]
assert check_gram(quadratic, [[1], [0]], gram)["verdict"] == "PROVED"
```

`check_gram(problem, basis, matrix)` checks Gram evidence. `basis` is a list of exponent vectors and `matrix` is a list of rows of rational pairs. RLS decides whether `Q` is positive semidefinite by exact symmetric elimination. If `Q` is not, the result is `gram.not_psd` together with a rational `witness` vector `v` for which `vᵀQv < 0`. `check_request(record)` accepts the full JSON shape. Points must assign each variable exactly once.

## Outcomes and exit codes

- **PROVED** requires an exact identity. **REFUTED** requires a negative value of the original polynomial. Both have status `CHECKED` and exit with code 0, so inspect `verdict` to see which one occurred.
- **UNKNOWN** with status `INVALID` or `INCOMPLETE` exits with code 1. The `rule` field names the diagnostic. An SOS mismatch returns the `residual`, which is the target minus the proposed sum. A proof failure returns the `path` of the failing node. For partial evidence, `blocked` applies only to appending more nonnegative squares. An open branch may still be impossible to complete.
- Malformed input (status `MALFORMED`, which includes a request with any version other than `ananta.rls.v2`) exits with code 2. A resource limit (status `RESOURCE_LIMIT`) exits with code 3. Both yield **UNKNOWN**.

## Resource limits

| Limit | Value |
| --- | --- |
| CLI input | one UTF-8 record, at most 1 MiB |
| Problem | at most 16 distinct ASCII identifiers, each at most 64 characters |
| Input polynomial | at most 256 terms, total degree at most 64, integers at most 256 bits |
| Evidence | at most 64 squares, 8 probes, 128 Gram basis monomials, 64 lemmas, 2,048 proof nodes and proof depth 32 |
| Arithmetic | at most 2^20 term products per request, 65,536 terms per intermediate polynomial, 2,048 bits per reduced numerator or denominator, and 1,024 returned residual terms |

## Lean replay

[`src/ananta/rls/lean.py`](../src/ananta/rls/lean.py) translates a `proof` or `gram` request that Python has already proved into a Lean 4 + Mathlib theorem over ℝ. The theorem statements, including each lemma's name (the SHA-256 of its statement), come from [`src/ananta/rls/lean_statement.py`](../src/ananta/rls/lean_statement.py), which reads the raw request and imports only the standard library; the proofs are rendered from the kernel's parse. A kernel bug in reading a statement or computing a content address therefore cannot change what Lean is asked to prove. Each proof node becomes one `have`: `sq_nonneg`, `add_nonneg`, `mul_nonneg`, lemma instantiation, and `nonneg_of_mul_nonneg_right` for `cancel`. A Gram matrix becomes the weighted squares of its exact LDLᵀ factorization. `ring` closes only the exact identities. Lean must accept the theorem, and `#print axioms` may report only `propext`, `Classical.choice` and `Quot.sound`. Replay requires `lake` (on `PATH` or in `~/.elan/bin`) and a built [`formal/AnantaFormal`](../formal/AnantaFormal/README.md) project, which pins Lean and Mathlib `v4.38.0-rc2`. Fetch the prebuilt Mathlib once with `lake exe cache get` in that directory; without it the Lean tests skip and say why.

```sh
python -m ananta.rls.lean --selfcheck       # built-in examples must pass; tampered copies must fail
python -m ananta.rls.lean request.json      # Python check, then Lean replay; exit 0 iff Lean accepts
```

With Mathlib already built, `--selfcheck` took 20 to 47 seconds in three runs on an M4 laptop.

## Ontology

The ontology is a log of two kinds of entry. A **lemma** is a statement that both the kernel and Lean proved. A **rule** is a named way to act on a goal; a person declares it, and it proves nothing.

[`rules.py`](../src/ananta/rls/rules.py) turns a rule and a goal into obligations. Applying a lemma through maps `m` subtracts `f(m)` and leaves the residual `r = p - f(m)`, which must be nonnegative everywhere. For the rule `apply_lemma`, `f` is the lemma's polynomial. For `apply_multiplied_lemma` the lemma is `s·f` for a sum of squares `s` that the step cancels, so `f` is the base form and not the lemma. The maps are filled one variable at a time, and where the unfilled variables are zero, `r` is already exact:

| Kind | Variables not set to zero | Use |
| --- | --- | --- |
| `axis` | the one being filled | small enough to show to a policy |
| `face` | every one filled so far | covers more; judge both, since a wrong fill can be `dead` on the axis and `open` on the face |

`judge` answers `met` (nothing is left), `dead` (negative at the returned `witness`, so no completion can work) or `open`. A `dead` answer is sound; an `open` one may still be hopeless, because only 64 fixed points are tried.

```python
from ananta.rls import standing
from ananta.rls.polynomial import Budget, compose
from ananta.rls.rules import judge, obligations
from ananta.rls.statement import statement

view = standing.view()                                  # the committed rules and lemmas
motzkin = statement(view.lemmas()[1]["statement"])      # a^4 b^2 + a^2 b^4 - 3 a^2 b^2 + 1 >= 0
steps = obligations(view.rule("apply_lemma"), motzkin)  # the goal here is the lemma itself
axis, face = steps[0]
image = compose(motzkin.target, [{(1, 0): 1}, {}], 2, Budget())  # a = a, b not filled yet
print(judge(face, image).code)
# met
```

The standing log, [`standing.jsonl`](../src/ananta/rls/standing.jsonl), holds the two rules and the lemmas of the Motzkin, Choi–Lam and Robinson forms. It opens only at the snapshot id in [`standing.py`](../src/ananta/rls/standing.py), so an altered log is refused. `python -m experiments.ontology.admit --out NEW.jsonl` writes the same bytes again through both checkers.

## Tests

```sh
python -m unittest discover -s tests/rls -t . -v
# The historical pilot interpolation checker additionally imports NumPy.
python -m experiments.sos_pilot.replay_rls
```

`tests/rls/test_lean.py` skips itself when `lake` or the Lean project is missing.

RLS covers only this polynomial fragment. Automatic formalization and recursive knowledge growth driven by a model remain research goals; see the [design](design/2026-12-22-ananta-end-to-end-design.md) and the [journal](../ANANTA_RESEARCH.md). The RLS idea comes from Ghosh, "A Critical Analysis of the Proposed Recursive Logic Subsystem for Self-Learning LLMs in Scientific Discovery" ([ResearchGate](https://www.researchgate.net/publication/395473790_A_Critical_Analysis_of_the_Proposed_Recursive_Logic_Subsystem_for_Self-Learning_LLMs_in_Scientific_Discovery)), a conceptual paper with no implementation ([digest](research/papers/rls.md)).
