# AnantaFormal

Lean 4 and Mathlib environment that `src/ananta/rls/lean.py` uses to replay proofs the RLS kernel has
checked. It holds no library of its own; each replay is a generated file run with
`lake env lean`.

Fetch the prebuilt Mathlib cache once, from this directory:

```sh
lake exe cache get
```

Check the replay from the repository root:

```sh
python -m ananta.rls.lean --selfcheck
```

An accepted proof may use only the axioms `propext`, `Classical.choice` and `Quot.sound`.
