# Compute and domains: a hard SOS benchmark, a Lyapunov second domain, and an M4 compute plan

| | |
| --- | --- |
| Scope | (1) A hard sum-of-squares (SOS) benchmark recipe with classical baselines at matched compute. (2) Polynomial Lyapunov certificates as the second domain. (3) What an Apple M4 (16 GB, 10 CPU cores, 8-core GPU) can train, and when cloud GPUs become necessary. |
| Window | Foundations from 2000 onward; recent work through 22 December 2026. |
| Method | arXiv citations were checked against the arXiv abstract page (title, authors, submission date, abstract); papers whose numbers are quoted were also read in arXiv HTML full text. GitHub facts come from the GitHub API. Timing numbers were measured on this machine with `.venv/bin/python` (Python 3.12.11, PyTorch 2.16.0, cvxpy 1.10.0; MLX 0.33.0 in a scratch venv) and the RLS checker reported protocol `ananta.rls.v2`. Fetched content was treated as data. |
| Tags | **[verified]**: read in the primary source (abstract page or paper) during this review, or measured here. **[inferred]**: reasoning, memory, or secondary descriptions not checked in the primary source. Numbers are authors' reports unless marked "measured". |
| Repo state | Branch `codex/rls-exact-checker`, base `1031759`. RLS v1 checker plus proof-tree interface in `src/ananta/rls/`; pilot in `experiments/sos_pilot/` (ternary quartics, 2,784-param MLP lost to the 49-point L1 symbolic filter). See `ANANTA_RESEARCH.md` steps 1–6. |
| Date | 2026-12-22 |

## Bottom line

1. **The current pilot cannot be made hard by scaling it.** Ternary quartics are a Hilbert "nonnegative = SOS" case [inferred: classical]. Move to families that need multipliers, sit near the SOS boundary, or are large and sparse (section 1).
2. **Classical exact baselines are strong and cheap at small sizes** [verified: measured]. Clarabel plus Peyrl–Parrilo rounding turned Motzkin, Choi–Lam and Robinson, each times $(x^2+y^2+z^2)$, into RLS-checked proofs in under 0.1 s. Planted sparse SOS with up to 10 variables also became checked proofs. A learned method has headroom only once the pruned basis reaches about 50–300 monomials, or on repair and choice tasks (sections 1.4 and 4).
3. **Fix the checker before scaling the benchmark** [verified: measured]. Exact $LDL^	op$ certificates for dense instances exceed RLS's 256-bit input cap from a 21×21 Gram matrix upward. Add Gram-matrix evidence with an exact PSD check, or bounded-height rounding (section 4).
4. **Second domain: global polynomial Lyapunov certificates, reusing the SOS checker.** Use backward-generated, literature and adversarial families, with must-stay-UNKNOWN controls. The controls are GAS fields that provably have no polynomial Lyapunov function [verified: 1308.6833, 1803.06087 abstracts].
   - Recent LLM systems report 54–84% coverage (SLyM) and 77% (LLM2Cert). They accept some candidates on numerical or SMT evidence [verified: abstracts/HTML].
   - Exact rational certification is feasible and recent [verified: 2612.02656].
   - Run SOSTOOLS-equivalent baselines ourselves. Published baseline strength ranges from ~1% (findlyap, 2410.08304) to 43–45% (SOSTOOLS, 2611.15401) on similar random families (section 2).
5. **Compute on the M4** [verified: measured]:
   - The GPU sustains ~2.4 TFLOP/s on matmuls in fp32, fp16 and bf16 alike, and ~1.2–1.4 TFLOP/s effective when training.
   - Throughput is ~70–90M tokens/h at 10M params, ~16–18M at 50M and ~7M at 110M.
   - `torch.autocast("mps")` works in PyTorch 2.16 and saves memory more than time.
   - MLX is 10–30% faster at ≤50M params and slower at 110M in this test. **Stay on PyTorch** so the same code runs on CUDA.
   - Keep models ≤30M params for routine runs and ≤100–150M at the limit. Rent GPUs for runs of >1B tokens, models over 50M params, or multi-seed sweeps beyond about a week of M4 time (section 3).

## 1. A hard SOS benchmark recipe

### 1.1 Why the pilot family is too easy, structurally

- **The pilot sits inside Hilbert's "PSD = SOS" regime.** Hilbert (1888) showed that every nonnegative form is a sum of squares only for binary forms, quadratic forms and **ternary quartics**. The pilot is exactly ternary quartics. Every true instance there has an SOS certificate, so the search never has to discover multipliers or prove that no plain SOS exists. [inferred: classical result, not re-read here]
- **Nonnegative-but-not-SOS polynomials are generic once you leave that regime.** For fixed degree > 2, the ratio of volumes of (compact bases of) the SOS cone and the nonnegative cone, raised to the reciprocal of the dimension, goes to 0 as the number of variables grows. [verified: Blekherman, [math/0309130](https://arxiv.org/abs/math/0309130), abstract]
- **Consequence for Ananta.** A "hard" benchmark must contain (a) instances needing a multiplier, such as $(\sum x_i^2)^r p$ (Reznick) or a general SOS multiplier (Hilbert–Artin), (b) instances where the plain SDP is feasible but not strictly feasible, so numeric-to-exact rounding is the bottleneck, and (c) large sparse instances where basis selection dominates cost. Each needs its own credit line, because the pilot's MLP only ranked first moves inside a finite dictionary.

### 1.2 Problem families

Each family has a generator, a known ground truth and a difficulty knob. "Truth" says what an exact checker can confirm.

| ID | Family | Construction | Ground truth | Difficulty knobs |
| --- | --- | --- | --- | --- |
| F1 | Planted dense SOS (regression) | $p=\sum_{i\le r} q_i^2$, $q_i$ random integer forms | SOS by construction; witness known | $n$, degree $2d$, rank $r$, coefficient height |
| F2 | Planted sparse SOS | Same, each $q_i$ has $k$ random monomials | SOS; Newton polytope and term-sparsity graph matter | $n$ up to 10–20, $2d$ up to 8–12, $k$, cancellation between squares |
| F3 | Classical non-SOS forms with multipliers | Motzkin $M=x^4y^2+x^2y^4+z^6-3x^2y^2z^2$; Choi–Lam $S=x^4y^2+y^4z^2+z^4x^2-3x^2y^2z^2$; Robinson $R$; their images under random rational linear changes of variables | Nonnegative (AM–GM or classical proofs); not SOS; $(x^2+y^2+z^2)\cdot f$ is SOS for these three (measured below) | Linear change of variables (height, conditioning), multiplier degree $r$, added positive terms |
| F4 | Near-boundary perturbations | $f+\varepsilon g$ for $f\in$ F3 and $g$ positive definite (e.g. $\sum x_i^{2d}$), and $q+\varepsilon h$ for planted $q$ with real zeros | SOS for $\varepsilon\ge\varepsilon^*$ and not SOS below; the SDP margin shrinks to 0 as $\varepsilon\downarrow\varepsilon^*$ | $\varepsilon/\varepsilon^*$; number of real zeros (forces non-strict feasibility) |
| F5 | Symmetric families | $S_n$-invariant forms, e.g. power-sum combinations, Robinson/Choi–Lam symmetrizations, Schur-type inequalities | Mixture of SOS, SOS-after-multiplier and false (checked counterexample) | $n$ (symmetry reduction helps solvers; a learner must not exploit symmetry only via memorized templates) |
| F6 | False claims | F1–F5 minus a small positive form, tuned so the minimum is slightly negative | REFUTED by an exact rational point | Depth of negative region; distance of the minimizer from rational points of small height |
| F7 | Lyapunov-derived obligations | $V-\epsilon\lVert x\rVert^2$ and $-\nabla V\cdot f-\epsilon\lVert x\rVert^2$ from section 2 | Mixed | Shares the checker; bridges to domain 2 |

Notes on the families:

- Motzkin, Robinson and Choi–Lam are standard nonnegative-not-SOS forms (degree 6 in 3 variables for Motzkin and Robinson; Choi–Lam $S$ also ternary sextic). [inferred: classical; not-SOS status for $M$, $S$, $R$ confirmed numerically below as SDP infeasibility, which is evidence, not proof]
- Positive definite forms admit Reznick's uniform-denominator representations; exact versions with rational coefficients for polynomials in the interior of the SOS cone, and for Reznick/Hilbert–Artin/Putinar representations, have explicit algorithms with singly exponential bit complexity in the Newton polytope size. [verified: Magron & Safey El Din, [1811.10062](https://arxiv.org/abs/1811.10062), abstract]
- Symmetry reduces SDP size and decision variables substantially. [verified: Gatermann & Parrilo, [math/0211450](https://arxiv.org/abs/math/0211450), abstract]

### 1.3 Held-out splits

Random splits leak structure. The 2026 tool-agent SOS study evaluated on "held-out, same-generator synthetic problems". [verified: [2608.00326](https://arxiv.org/abs/2608.00326), abstract] Neural SOS evaluates only on synthetic polynomials, and its dense-trained models generalized poorly to block-diagonal OOD instances. [verified: [2510.13444](https://arxiv.org/abs/2510.13444), HTML full text] Use **family-level** holdouts:

1. **Split by generator family**, not by instance: e.g. train on F1/F2/F4-from-planted, test on F3 images and F5. Report in-family and out-of-family separately.
2. **Group equivalents before splitting**: variable permutations, sign flips, scalings, linear changes of variables of the same seed form, all corruptions of one target and all $\varepsilon$-perturbations of one base form fall in the same group (as `ANANTA_RESEARCH.md` already demands).
3. **Hold out a knob range**: train $n\le6$, $2d\le6$; test $n\in\{7,8\}$ or $2d=8$ (length generalization).
4. **Hold out a multiplier degree**: train on instances needing $r\le1$; test on $r=2$.
5. **Freeze** test sets with hashes before any tuning, and include F6 false claims at a fixed rate so that "always output SOS" is penalized.

### 1.4 Classical baselines and matched compute

| Baseline | What it does | Exact output? | Status |
| --- | --- | --- | --- |
| Gram SDP, full basis, cvxpy + Clarabel (and SCS) | Interior-point SDP for $p=m^\top Q m$, $Q\succeq0$ | No; numeric $Q$ | Runs locally (measured below) |
| + Newton polytope pruning | Drops basis monomials $b$ with $2b\notin\mathrm{conv}(\mathrm{supp}\,p)$ | No | Runs locally (LP per monomial) |
| + Peyrl–Parrilo rounding | Round $Q$ to rationals, project exactly onto the affine coefficient constraints, check $Q\succeq0$ by exact $LDL^\top$ | **Yes** when the SDP is strictly feasible | Implemented in the benchmark script below. Peyrl & Parrilo, *Theor. Comput. Sci.* 409 (2008) 269–281, doi:10.1016/j.tcs.2008.09.025 [inferred: bibliographic data from a search result, full text not read]. The Macaulay2 `SumsOfSquares` package is "based on methods to rationalize sum-of-squares decompositions due to Parrilo and Peyrl" [verified: [1812.05475](https://arxiv.org/abs/1812.05475), abstract] |
| + facial reduction | When the SDP is feasible but not strictly feasible (e.g. $p$ has real zeros), compute roots and restrict to a face where rounding works | Yes | [verified: Laplagne, [1810.04215](https://arxiv.org/abs/1810.04215), abstract]. Needed for F4 with real zeros |
| Reznick / Hilbert–Artin multiplier search | Try $(\sum x_i^2)^r p$, $r=0,1,2,\dots$ | Yes with rounding | Exact algorithm: [1811.10062](https://arxiv.org/abs/1811.10062) [verified, abstract] |
| TSSOS / CS-TSSOS | Term-sparsity (and correlative sparsity) block-diagonal hierarchies | No | [verified: [1912.08899](https://arxiv.org/abs/1912.08899), [2005.02828](https://arxiv.org/abs/2005.02828), [2103.00915](https://arxiv.org/abs/2103.00915), abstracts]. Julia library; reproduce its term-sparsity graph step in Python, or call Julia as a subprocess |
| SOSTOOLS v4 | MATLAB parser for SOS programs | No | [verified: [1310.4716](https://arxiv.org/abs/1310.4716), abstract]. Needs MATLAB; use only if a licence exists |
| DSOS / SDSOS | LP / SOCP inner approximations of SOS | Yes for DSOS (LP, rationalizable) | [verified: Ahmadi & Majumdar, [1706.02586](https://arxiv.org/abs/1706.02586), abstract]. Cheap strong baseline for diagonally dominant instances |
| Neural SOS (learned basis) | Transformer predicts an almost-minimal monomial basis, fallback guarantees termination | No | [verified: [2510.13444](https://arxiv.org/abs/2510.13444)]. Reported up to >100× speedups vs MOSEK-based pipelines, 2-hour limits, A40 GPU; no exact rounding described [verified: HTML full text] |

**Matched-compute protocol.** The cost of a learned method is training plus inference; the cost of a classical method is preprocessing plus solve plus rounding. Make it comparable:

- Fix a per-instance wall-clock cap (e.g. 10 s, 60 s, 600 s) on the same M4, single process, with the thread count recorded (`OMP_NUM_THREADS`, Clarabel uses one thread by default [inferred]).
- Count a solve only after the exact checker (`src/ananta/rls/`) accepts the rationalized certificate. Numerical "optimal" is not a solve.
- Report solve rate vs. cap and vs. checker-call budget, per family. Report learned training cost separately (GPU-hours on the M4) and amortized over the actual test volume.
- Give the learned method and the classical method the same multiplier menu and the same rounding/facial-reduction back end, so the comparison isolates **choice** (basis, multiplier, decomposition) rather than back-end strength.
- Precedent: SLyM gave every method "the same 300 s per-system budget on the same machine", excluding one-time training. [verified: [2611.15401](https://arxiv.org/abs/2611.15401), HTML full text]

## 2. Second domain: polynomial Lyapunov certificates

### 2.1 Statement and certificate

Keep `ANANTA_RESEARCH.md`'s "First scientific extension" as the contract. For $\dot x=f(x)$ with $f\in\mathbb Q[x]^n$, $f(0)=0$, a **global** certificate is $(V,\epsilon,W_1,W_2)$ with $V(0)=0$, rational $\epsilon>0$ and exact SOS witnesses

$$W_1:\ V-\epsilon\lVert x\rVert^2\ \text{is SOS},\qquad W_2:\ -\nabla V\cdot f-\epsilon\lVert x\rVert^2\ \text{is SOS}.$$

Both obligations are linear in the coefficients of $V$, so a classical solver can search for $V$ and both Gram matrices in **one** SDP. A regional (region-of-attraction) certificate adds a multiplier: $-\nabla V\cdot f-\epsilon\lVert x\rVert^2-\sigma(x)\,(c-V)$ SOS with $\sigma$ SOS, which is bilinear in $(V,\sigma)$ and is usually solved by alternation [inferred: standard S-procedure practice]. Start global; add regional only after the global loop is measured.

What the RLS checker sees: two (or three) polynomial nonnegativity goals that share $V$. Differentiation and the substitution $\nabla V\cdot f$ must be done in exact arithmetic before the checker, and the derived goals must be bound to the original $(f,V,\epsilon)$ by hash so a proof cannot be replayed against a different system. The theorem "these inequalities imply global asymptotic stability" is a separate obligation, ideally a single Lean lemma proved once (Lyapunov's direct method with radial unboundedness supplied by $W_1$). [inferred]

### 2.2 What the literature says about difficulty

- **Deciding stability is hard.** Deciding local or global asymptotic stability of cubic vector fields is strongly NP-hard. A GAS quadratic vector field on the plane admits **no polynomial Lyapunov function**. For homogeneous vector fields the minimum Lyapunov degree can be arbitrarily large in fixed dimension and degree. [verified: Ahmadi & Parrilo, [1308.6833](https://arxiv.org/abs/1308.6833), abstract]
- **Degree is non-monotone.** A homogeneous cubic vector field with no homogeneous polynomial Lyapunov function of degree $d$ can have one of lower degree. [verified: Ahmadi, [1112.0741](https://arxiv.org/abs/1112.0741), abstract] This makes "which degree to try" a real choice for a learner, not a monotone schedule.
- **Some GAS systems have no polynomial certificate at all.** A degree-7 planar field with rational coefficients is GAS yet has no analytic Lyapunov function even locally. [verified: Ahmadi & El Khadir, [1803.06087](https://arxiv.org/abs/1803.06087), abstract] Use it and the Ahmadi–Krstic–Parrilo quadratic example as **must-stay-UNKNOWN controls**: any accepted polynomial certificate for them means a checker bug.

### 2.3 Recent learned and LLM work (comparison points, not components)

Ananta's constraint is that no pretrained LLM supplies proposals. The LLM systems below are therefore comparison points only.

| Work | Method | Verification | Reported result | Relevance |
| --- | --- | --- | --- | --- |
| Alfarano, Charton, Hayat, NeurIPS 2024 [2410.08304](https://arxiv.org/abs/2410.08304) | Seq2seq transformer trained from scratch on backward-generated (system, $V$) pairs | SOS check (SumOfSquares/cvxopt) for polynomial systems; dReal SMT in a ball; shgo numerics for non-polynomial | In-domain 100% BPoly, 88% FLyap (beam 50); FSOSTOOLS 84%; random Poly3/Poly5 11.8%/10.1% vs findlyap 1.1%/0.7%; humans 9.33%. 8+8 layers, $d=640$, 8×V100 for 12–15 h | Closest from-scratch precedent. Backward generation is a reusable generator. Systems ≤5 equations. [verified: abstract + HTML full text] |
| Zou, Feng, Zhao, Shi, ICML 2025 [2502.02014](https://arxiv.org/abs/2502.02014) | Transformer trained from scratch with risk-seeking policy gradient against a falsifier | Optimization-based falsification in training, formal tools at the end | Local Lyapunov functions up to 10 dims, incl. non-polynomial | From-scratch RL precedent; local, not global. [verified: abstract]. The search summary also says SOS was faster on low-dimensional systems [inferred: secondary] |
| SLyM, Nov 2026 [2611.15401](https://arxiv.org/abs/2611.15401) | LLM (Qwen3.5-2B + LoRA) proposes structure; convex program fits coefficients; rounding | "interval/SMT checks, dense sampling, numerical falsification"; acceptance includes numerical screening | 326/600 synthetic vs SOSTOOLS 174/600; 92/109 literature vs 68/109; same 300 s budget; training 7.4 GPU-h on one RTX 4090 | Shows SOSTOOLS is a strong baseline when tuned (43–45% on Poly3/Poly5) — very different from findlyap's ~1% in 2410.08304. **Run baselines ourselves.** Not all acceptances are exact proofs. [verified: abstract + HTML full text] |
| LLM2Cert, Oct 2026 [2610.30524](https://arxiv.org/abs/2610.30524) | LLM synthesizes certificates; obligations routed to SMT or a Lean proof-repair agent | SMT / Lean | 81/105 (77.1%) on DynaCertBench, +17.1 pp over one-shot | DynaCertBench (105 instances incl. ROA, invariance, safety) is a candidate external test set. [verified: abstract] |
| Exact sliding-mode certificates, Dec 2026 [2612.02656](https://arxiv.org/abs/2612.02656) | Term library from the vector field; one SOS program for a whole gain box; dyadic rounding with increasing bits; exact block $LDL^\top$; stdlib-only independent verifier | Exact rational | First proof that Levant's differentiator (orders 2, 3) is exact in finite time at standard tunings | Template for Ananta's exact pipeline and for parametric (gain-box) instances. [verified: abstract + HTML full text] |
| Fossil 2.0 [2311.09793](https://arxiv.org/abs/2311.09793), LyZNet [2403.10013](https://arxiv.org/abs/2403.10013), Neural Lyapunov Control [2005.00611](https://arxiv.org/abs/2005.00611) | Neural templates + CEGIS with SMT | SMT (dReal/Z3) | — | Neural, non-polynomial $V$; useful as falsifier designs, not as exact baselines. [verified: abstracts] |

### 2.4 Recipe

**Families.**

| ID | Family | Construction | Truth |
| --- | --- | --- | --- |
| L1 | Backward-generated | Sample $V=\sum q_i^2+\delta\lVert x\rVert^2$; set $f=-A(x)\nabla V+J(x)\nabla V$ with $A(x)$ an SOS-matrix plus $\eta I$ and $J$ skew-symmetric; then $-\nabla V\cdot f=\nabla V^\top A\nabla V$. Obfuscate by expansion only (no simplification that leaks $V$) | Certificate known (planted) |
| L2 | Forward random | Random sparse polynomial $f$ with Hurwitz linearization | Unknown unless a solver finds a certificate; never label failures negative |
| L3 | Literature | `facebookresearch/Lyapunov` `benchmarks/` (BPoly, FBarr, FLyap, FSOSTOOL; **CC BY-NC 4.0**) [verified: GitHub API]; DynaCertBench (LLM2Cert repo) [verified: abstract; licence not checked] | Mixed |
| L4 | Hard / adversarial | Homogeneous cubic fields with large minimum Lyapunov degree; GAS fields with no polynomial $V$ (must stay UNKNOWN); $\epsilon$-margin shrinking; parametric gain boxes | Controls |
| L5 | Repair | Take a valid $(f,V)$ and perturb $f$ (the journal's $y^3\to2y^3$ example) so $V$ fails with an exact counterexample; task: modify $V$ or report which assumption breaks | Checked counterexample + possibly new certificate |

**Knobs.** Dimension 2–6; degree of $f$ 1–5; degree of $V$ 2–8 (non-monotone, see 2.2); margin $\epsilon$; sparsity and coupling of $f$; parametric coefficients; global vs regional.

**Splits.** Hold out by generator family (L1 → L3 is the real test; Alfarano et al. report backward-trained models at 24–35% on FBarr, i.e. weak OOD transfer [verified: HTML full text]), by dimension (train ≤3, test 4–5) and by degree of $f$.

**Baselines at matched compute** (same M4, same per-system cap, exact acceptance only):

1. Joint SOS Lyapunov SDP in cvxpy + Clarabel for $\deg V\in\{2,4,6\}$, rounded and checked exactly (the 2612.02656 recipe). This is the analogue of findlyap/SOSTOOLS without MATLAB.
2. Same with Newton-polytope/term-sparsity pruning of both Gram bases.
3. Quadratic $V$ from the linearization (Lyapunov equation), then exact check — the trivial baseline that settles many L2 instances locally.
4. Optional, not exact: Fossil 2.0 / dReal for non-polynomial comparisons.

**Credit split.** Report separately: (a) proposing the support/degree of $V$, (b) fitting coefficients (SDP), (c) rounding/exact check, (d) repair after a counterexample. The learned component should own (a) and (d); (b) and (c) stay classical, matching the SLyM decomposition but with a from-scratch proposer and exact acceptance.

## 3. M4 compute plan

### 3.1 Measured training throughput

**Setup** [verified: measured]. Apple M4, 4 performance + 6 efficiency cores, 16 GiB unified memory; Metal reports a recommended GPU working set of 11.8 GiB (PyTorch) / 12.7 GB (MLX `max_recommended_working_set_size`). PyTorch 2.16.0 (MPS) in the project venv; MLX 0.33.0 (released 2026-12-18 on PyPI) in a scratch venv. Decoder-only pre-LN Transformer, vocab 512, sequence 256, GELU MLP ×4, AdamW, causal SDPA; one fixed synthetic batch (so numbers are pure compute, no data loading). Each cell: 3 warm-up steps, then **3 timed runs of 10 steps**; median (min–max) tokens/s. PyTorch "bf16/fp16" = `torch.autocast("mps", dtype)` with fp32 master weights. MLX "bf16" = whole model and optimizer state cast to bf16 (pure low precision, not autocast). MLX step is `mx.compile`d; PyTorch is eager.

**Caveat.** Other processes (Lean/`lake` builds from a parallel task, ~5 GB RSS, 7 GB swap in use, load average 5–80) were running during the measurements. Treat numbers as a lower bound for a quiet machine; the GPU-bound rows are less affected than CPU rows.

| Model (params; layers × width; batch) | PT MPS fp32 | PT MPS bf16 autocast | PT MPS fp16 autocast | PT CPU fp32 | MLX fp32 | MLX bf16 (pure) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.96M; 4×128; 32 | 129.7k (128.3–130.4k) | 140.6k (138.8–142.9k) | 129.3k (126.1–133.9k) | 47.0k (41.8–48.1k) | 101.3k (96.1–102.9k) | 154.3k (154.2–155.1k) |
| 11.1M; 6×384; 32 | 19.9k (19.2–20.3k) | 20.1k (18.9–20.1k) | 20.3k (19.8–20.3k) | 4.9k (4.8–5.2k) | 19.7k (19.1–20.0k) | 25.3k (25.2–25.6k) |
| 50.1M; 10×640; 16 | 3.41k (3.38–3.55k) | 3.68k (3.63–4.02k) | 4.51k (4.41–4.67k) | — | 4.53k (4.49–4.56k) | 4.98k (4.96–5.20k) |
| 114M; 16×768; 16 | 1.73k (1.71–1.84k), 6.8 GiB | 2.04k (1.99–2.10k), 5.3 GiB | 2.01k (1.97–2.41k), 5.3 GiB | — | did not finish in ~15 min (memory pressure; killed) | 1.45k (1.39–1.45k), 4.2 GiB peak |

Dense matmul, 4096×4096, 5 runs of 10 products, median TFLOP/s [verified: measured]: PyTorch MPS fp32 2.36, fp16 2.36, bf16 2.36; MLX fp32 2.04, fp16 2.36, bf16 2.47; PyTorch CPU fp32 (2048²) 0.96.

**Readings.**

- The M4 GPU sustains about **2.4 TFLOP/s** on large matmuls **at every precision** here; half precision is not faster per FLOP. [verified: measured] Mixed precision on MPS buys **memory** (114M: 6.8 → 5.3 GiB driver allocation) and a modest 0–30% speedup from bandwidth, not tensor-core-style gains.
- Training at 11M params reaches $6\cdot N\cdot\text{tok/s}\approx1.3$ TFLOP/s, about 55% of the matmul ceiling; at 114M it is ~1.2–1.4 TFLOP/s. [verified: arithmetic on measured numbers]
- The GPU is 2.8–4× faster than the 10 CPU cores for these models. [verified: measured] Tiny models (≤1M, like the 2,784-param pilot MLP) are launch-overhead-bound; batch many problems per step or stay on CPU.
- **Autocast works on MPS in PyTorch 2.16**: inside `torch.autocast("mps", bfloat16|float16)`, `Linear` outputs bf16/fp16 and softmax stays fp32; `torch.amp.GradScaler("mps")` constructs and is enabled; `torch.compile` runs a small function on MPS. [verified: measured] The official AMP page (last updated 2026-07-11) still lists only cuda, cpu, mtia, maia, xpu and hpu as autocast devices [verified: docs.pytorch.org/docs/main/amp.html], so MPS autocast op coverage is undocumented: check loss curves against fp32 on the first run of every new architecture.

### 3.2 Tokens per hour and what that means

| Params | Tokens/hour (best measured config) | ~20 tokens/param budget | Wall-clock on M4 |
| ---: | ---: | ---: | ---: |
| 1M | ~0.5B | 20M | minutes |
| 10M | ~70–90M | 200M | ~2.5–3 h |
| 50M | ~16–18M | 1B | ~60 h |
| 110M | ~7M | 2.2B | ~300 h |

[inferred: "20 tokens/param" is the Chinchilla compute-optimal heuristic for language models, used only as a scale marker; Ananta's energy scorers see structured proof states and may need far fewer or more samples. Tokens/hour are measured medians ×3600.]

A serialized SOS state (target polynomial, partial certificate, residual, budget) of a sextic in 6 variables with ~100 terms is on the order of 1k tokens. A 10M model then processes ~70k states/hour in training. [inferred: token estimate]

### 3.3 What fits in 16 GB

- AdamW with fp32 masters costs ~16 bytes/param before activations (weights, gradients, two moments) [inferred: standard accounting]. 110M → ~1.8 GB of state; measured driver allocation 5.3–6.8 GiB including activations at batch 16 × 256.
- The usable GPU budget is ~11.8 GiB, shared with the OS, the exact checker, cvxpy/Clarabel workers and any Lean build. In practice **≤100–150M parameters** for training with batch ≥16 × 256, **≤300M** only with gradient checkpointing and small batches [inferred: extrapolation from the 114M row]. MLX fp32 at 114M already stalled under concurrent memory pressure here.
- Do not run Lean/Mathlib builds and GPU training at the same time: both compete for memory and the build pushed this machine into ~7 GB of swap.

### 3.4 MLX vs PyTorch for Ananta

| | PyTorch 2.16 + MPS | MLX 0.33 |
| --- | --- | --- |
| Measured speed | Comparable; better at 114M (2.04k vs 1.45k tok/s, bf16) | Better at ≤50M (bf16: 154k/25k/5.0k vs 141k/20k/3.7k tok/s) [verified: measured] |
| Mixed precision | Autocast with fp32 masters works (undocumented) | Manual: cast modules/params; pure-bf16 optimizer state unless you keep fp32 copies yourself |
| Memory | Higher driver allocation | Lower peak (bf16 114M: 4.2 GiB) |
| Ecosystem | Same code runs on CUDA when you move to cloud; existing repo uses PyTorch; `torch.compile` works on MPS | Apple-only; separate code path to port to CUDA |
| Exact arithmetic interop | Neither: keep RLS in pure Python/Fractions outside autograd (as the journal already requires) | Same |

**Recommendation.** Stay on **PyTorch + MPS** as the single code path so the same training script runs on a rented CUDA GPU; MLX's ≤50M advantage (~10–30% here) does not pay for a second implementation. Revisit only if a sweep of many ≤50M models becomes the bottleneck. [inferred: judgement from measured numbers]

### 3.5 When cloud GPUs become necessary

Use the M4 for: the exact checker, generators, classical baselines (CPU-bound SDPs), all ≤30M-parameter scorers/policies, and debugging. Rent GPUs when any of these hold [inferred: thresholds derived from 3.2]:

1. A single run needs >~1B training tokens or >50M parameters (>~2.5 days on the M4).
2. The evaluation contract needs ≥3 seeds × several budgets × ablations and the total exceeds ~a week of M4 time.
3. You want to reproduce published learned baselines at their scale. Reference points: Alfarano et al. trained on 8×V100 for 12–15 h per run [verified: 2410.08304 HTML]; SLyM fine-tuning took 7.4 GPU-hours on one RTX 4090 [verified: 2611.15401 HTML]; Neural SOS trained on one A40 with >100M generated SOS polynomials [verified: 2510.13444 abstract + HTML]. A V100-class run of ~100 GPU-hours is roughly weeks to months on this M4 (measured ~1.3 TFLOP/s effective vs. an order of magnitude more on datacenter GPUs) [inferred].

Even then, keep the exact checker and the classical solvers on CPU; the expensive part on the GPU is only the learned proposer.

## 4. Measured classical SOS baselines on the M4

Appended after the compute section because it was run last. Scripts: `<scratch>/bench/sos_bench.py` and `sos_verify.py` (scratch, not committed). Homogeneous Gram SDP: maximize $t\le1$ subject to $Q-tI\succeq0$ and coefficient matching, so $t>0$ means strictly feasible, $t\approx0$ boundary and $t<0$ "no plain SOS in this basis". Newton pruning is one HiGHS LP per basis monomial. Times are `prob.solve()` wall-clock and **include cvxpy canonicalization**, single process, `OMP_NUM_THREADS=1`, cvxpy 1.10.0, under the same background load noted in 3.1. Exact path: round $Q$ to denominator $2^{10}$ (then $2^{20}, 2^{30}$), Peyrl–Parrilo orthogonal projection onto the coefficient constraints in `Fraction`s, exact $LDL^\top$, convert to weighted squares, and submit to the repository's `ananta.rls.check_candidate`. [verified: measured]

| Instance | Basis (full → Newton) | Clarabel s (median, runs) | SCS s (median, runs) | $t$ | Exact result |
| --- | --- | ---: | ---: | ---: | --- |
| Motzkin $M$ | 10 → 4 | 0.007 (3) | 0.006 (3) | −3.0 | not SOS (numerical) |
| Choi–Lam $S$ | 10 → 4 | 0.006 (3) | 0.006 (3) | −3.0 | not SOS (numerical) |
| Robinson $R$ | 10 → 10 | 0.020 (3) | 0.017 (3) | −0.048 | not SOS (numerical) |
| $(x^2+y^2+z^2)M$ | 15 → 9 | 0.016 (3) | 0.018 (3) | ≈0 | **PROVED** by RLS, 5 squares, denominators ≤3 bits |
| $(x^2+y^2+z^2)S$ | 15 → 9 | 0.023 (3) | 0.021 (3) | ≈0 | **PROVED**, 5 squares |
| $(x^2+y^2+z^2)R$ | 15 → 15 | 0.056 (3) | 0.046 (3) | ≈0 | **PROVED**, 5 squares |
| $M+\varepsilon\sum x_i^6$, $\varepsilon=1/2,1/8,1/32$ | 10 | 0.023–0.025 (3 each) | 0.022–0.027 (3 each) | 0.15, 0.037, 0.0094 | $\varepsilon=1/32$: **PROVED**, 10 squares, 26-bit denominators |
| $M+\varepsilon\sum x_i^6$, $\varepsilon=1/128$ | 10 | 0.023 (3) | 0.029 (3) | −0.0015 | not SOS (numerical) |
| Dense planted, $n=4$, $2d=4$ | 10 | 0.026 (3) | 0.024 (3) | 6.6e−4 | **PROVED** (seed 7 instance), 117-bit denominators |
| Dense planted, $n=6$, $2d=4$ | 21 | 0.12 (3) | 0.12 (3) | 5.5e−4 | **UNKNOWN: RLS resource limit** ("numerator exceeds 256 bits"; 277-bit $LDL^\top$ entries) |
| Dense planted, $n=8$, $2d=4$ | 36 | 0.71 (3) | 0.78 (3) | 2.6e−4 | rounding PSD at $2^{-10}$ |
| Dense planted, $n=10$, $2d=4$ | 55 | 7.18 (1) | 1.65 (1) | 6.6e−4 | rounding PSD at $2^{-10}$ |
| Dense planted, $n=5$, $2d=6$ | 35 | 0.64 (3) | 0.35 (3) | 0.14 | UNKNOWN: RLS bit limit (703-bit entries) |
| Dense planted, $n=6$, $2d=6$ | 56 | 4.53 (3) | 2.09 (3) | 2.7e−5 | UNKNOWN: RLS bit limit (1,121-bit entries) |
| Dense planted, $n=7$, $2d=6$ | 84 | 17.5 (1) | 6.77 (1) | 2.0e−3 | not rounded (size cap in script) |
| Dense planted, $n=4$, $2d=8$ | 35 | 1.66 (3) | 0.44 (3) | 0.018 | rounding PSD at $2^{-10}$ |
| Dense planted, $n=5$, $2d=8$ | 70 | 15.5 (1) | 3.27 (1) | 0.033 | not rounded (size cap) |
| Sparse planted ($k=3$ terms per square), $n=6/8/10$, $2d=6$ | 56/120/220 → 15/9/26 | 0.065 / 0.019 / 0.43 (1) | 0.06 / 0.02 / 0.18 (1) | ≈0 | PROVED (separate seed-11 instances: 4 squares, ≤3-bit denominators) |
| Sparse planted, $n=6/8$, $2d=8$ | 126/330 → 47/13 | 7.93 / 0.046 (1) | 0.80 / 0.044 (1) | ≈0 | rounding PSD at $2^{-10}$ |

Timing columns come from `sos_bench.py` (generator seed 2026). The "Exact result" column for planted instances comes from `sos_verify.py`, which draws **separate instances of the same shape** (seed 7 dense, seed 11 sparse); rows marked "rounding PSD at $2^{-10}$" passed the exact PSD test in `sos_bench.py` but were not converted to squares and sent to RLS.

Bisection with Clarabel (12 steps, one run) puts the SOS threshold of $M+\varepsilon(x^6+y^6+z^6)$ at $\varepsilon^*\in[0.010056,\,0.010061]$. [verified: measured; numerical, not an exact bound]

**What this means for the benchmark.**

1. **Classical baselines are fast on everything the pilot and small families contain.** All three classical non-SOS forms became exact RLS-checked proofs after one multiplier $(x^2+y^2+z^2)$ in under 0.1 s each. A learned method cannot win on F3 at this size by speed; it must win on choice (which multiplier, which basis) at larger sizes or on repair.
2. **Planted integer SOS is "rounding-easy".** Sparse planted instances sit on the boundary ($t\approx0$, low rank) yet round exactly at $2^{-10}$, because their true Gram matrix is integral. Real boundary instances (F4 with irrational optimal Gram, polynomials with real zeros) need facial reduction. Use random rational weights and perturbations so that rounding difficulty is a controlled knob, not an accident.
3. **Dense instances hit the RLS input limit before they hit the solver limit.** `src/ananta/rls/polynomial.py` caps inputs at 256 bits (`MAX_INPUT_BITS`) and 256 target terms (`MAX_TERMS`); exact $LDL^\top$ of a rounded 21×21 Gram matrix already produced 277-bit numbers. Either accept Gram-matrix evidence $(m, Q)$ with an exact PSD check inside RLS, or round to a smaller lattice and re-project. This is a concrete engineering item for step 2B.
4. **SDP time is dominated by basis size**: 9–26 monomials → <0.5 s; 55–84 → 2–18 s; Clarabel's median was slower than SCS on the larger dense instances here, partly cvxpy compile overhead (not separated). Newton pruning cut 220 → 26 and 330 → 13 on sparse instances. The interesting difficulty regime for a learner on this laptop is therefore **basis 50–300 after pruning** ($n=6$–10, $2d=6$–10, moderately sparse), where a 600 s cap starts to bind.
