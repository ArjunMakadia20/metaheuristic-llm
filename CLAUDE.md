# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Location

This directory (`metaheuristic-llm/metaheuristic-llm/`) is the **git repository
root** and the Python project root — `pyproject.toml`, `src/`, `tests/`, and
`examples/` live here. A Claude session may be launched from the *parent*
folder (`d:\metaheuristic-llm`); if so, `cd` into this directory first. All
commands below assume you are in this directory.

## Zero-cost constraint (hard rule)

This project must never incur a charge. Only two backends may ever run:
`MockBackend` (offline heuristic) and `OllamaBackend` (local qwen3:8b at
`localhost:11434`). `AnthropicBackend` is **intentionally disabled** — its
`__init__` raises `RuntimeError`; it exists only as a design illustration of
the hosted-API shape. There is no `--real` CLI flag. Do not add any paid API,
key, cloud call, or billable dependency. If a change would touch a paid path,
stop and flag it.

## Commands

```bash
pip install -e ".[dev]"     # install package + pytest, editable
pytest -q                   # run all tests (33, fully offline, no Ollama needed)
pytest tests/test_core.py::test_llm_solver_offline -v          # single test
python examples/run_benchmark.py                # benchmark, MockBackend (offline)
python examples/run_benchmark.py --ollama       # benchmark, local qwen3:8b via Ollama
python examples/run_benchmark.py --ollama --model qwen3:8b --sizes 15 25
```

There is no lint/format/type-check tooling configured — `pytest` is the only gate.

Running `--ollama` needs the Ollama server up (`ollama serve`) with the model
pulled (`ollama pull qwen3:8b`). The LLM solver is slow relative to the
classical baselines (seconds per call), so for quick iteration prefer a single
small `--sizes` value.

## Architecture

`mhllm` is a problem-agnostic library for LLM-guided metaheuristics on
combinatorial optimization, benchmarked against classical baselines. Everything
is written against abstract interfaces so a new problem type only requires a new
`problems/` subclass — solvers, agents, and the harness are unaffected.

```
src/mhllm/
├── problems/   Problem/Solution ABCs (base.py) + bin_packing.py (only problem so far)
├── solvers/    Solver ABC + SolveResult (base.py), classical.py (greedy/SA/GA), llm_solver.py
├── agents/     backend.py (LLMBackend + Mock/Anthropic/Ollama), agents.py (Init/Modify/Repair)
└── benchmark/  harness.py — multi-seed runs, gap-to-lower-bound, feasibility, trust counters
```

**Core abstractions** (`problems/base.py`, `solvers/base.py`): `Problem` owns
instance data and implements `evaluate`, `is_feasible`, `random_solution`,
`describe` (plain-text for the prompt), `lower_bound` (for gaps). `Solution` is
a generic dataclass (`repr`, `cost`, `feasible`, `meta`). `Solver.solve(problem,
seed=...)` returns a `SolveResult` (best, wall time, convergence `history`,
`stats`).

**LLM backend** (`agents/backend.py`) — agents call
`LLMBackend.complete(prompt, system=, seed=)` and never know which backend
answered. `OllamaBackend` uses the **`/api/chat`** endpoint with a top-level
**`think: false`** (qwen3 thinks by default; on `/api/generate` the switch is
ignored and a thinking transcript can time out or return empty) plus a
`num_predict` cap so a runaway response is bounded. It logs a visible WARNING
and sets `meta["empty"]` on an empty/truncated reply — no silent degradation.

**Agent roles** (`agents/agents.py`):
- `InitializationAgent` — seeds a pool, varying strategy per member.
- `ModificationAgent` — the LLM local-search move. Default `mode="move"`: the
  model returns ONE tiny move as JSON, **validated and applied in code** so
  feasibility is guaranteed by construction. Four families:
  `{"merge":[i,j]}` (combine two bins), `{"empty":b}` (redistribute a whole
  bin's items into other bins' gaps — the count-dropping compound move),
  `{"swap":[a,b]}` (exchange two items across bins — a cost-neutral plateau move
  that opens gaps), and `{"move":{"item":k,"to":j}}` (relocate). The prompt
  (`_move_prompt`) leads with a computed **SITUATION** — which pairs are legally
  mergeable, whether the lightest bin is directly emptyable, or (else) the exact
  blocking item and largest gap — because an 8B model mis-does that arithmetic
  itself. `mode="assignment"` (re-emit the whole n-int vector) is kept for the
  ablation.
- `RepairAgent` — **feasibility-preserving**: evicts items only from
  over-capacity bins (largest-first) and first-fit-decreasing re-places them,
  leaving already-feasible bins intact, so a near-miss consolidation is patched
  rather than discarded. Always terminates feasible.

`_parse_assignment` is defensive (whole-text JSON → balanced-brace scan →
bare-list fallback; coerces integral floats / quoted digits; rejects bools and
echoed sizes). It returns `None` on failure; callers **log a visible WARNING and
tag `meta["fallback"]`** rather than silently substituting a heuristic.

`LLMMetaheuristic` (`solvers/llm_solver.py`) is the solver under study: an
evolutionary loop where the mutation operator is `ModificationAgent`. Supporting
mechanisms:
- **Warm start** — the population is seeded with a deterministic FFD packing
  (`_warm_start`), so the solver never finishes worse than greedy and the modify
  operator refines a strong incumbent. Any result *below* greedy is
  attributable to the model, not the seed.
- **Sideways acceptance** (`sideways=`) — in move mode a single move rarely
  *strictly* cuts the bin count, so equal-cost moves must be accepted or the
  operator is inert. `"plateau"` accepts any non-worsening feasible move;
  `"concentrate"` (default) accepts a sideways move only if it raises the fill
  potential `sum(load^2)` — the direction that makes a later empty/merge
  possible. The global best only advances on a real improvement, so the greedy
  floor holds either way.
- **Best-of-N** (`samples_per_move=`, default 1) — optionally draw N candidate
  moves per step and keep the model's own best (lowest cost, then highest
  concentration). The model still generates every candidate, so trust metrics
  stay honest.

`stats["fallbacks"]`/`["repairs"]` are the **trust surface**: a `--ollama` run
with `fallbacks=0` provably used the model for every accepted solution. The
benchmark table (`benchmark/harness.py`) surfaces both columns.

## Adding a new problem type

Subclass `Problem` in `problems/<name>.py` implementing the five abstract
methods. If the solution `repr` is a list of ints, `classical.py`'s GA/SA work
unmodified; `GreedySolver` and `_warm_start` special-case `bin_packing` (they
call `_first_fit`) and need a branch for a new problem's construction heuristic.

## Current state / next steps

_Updated 2026-07-08 (session 4: richer move set; session 5: operator probe). On
**`dev`** (do new work here; leave `main` untouched). Session 4 added, on top of
the single-merge move operator: the `empty` and `swap` move families, the
state-aware `_move_prompt`, `sideways="concentrate"` acceptance, and opt-in
`best-of-N` sampling — then benchmarked on real qwen3:8b across 21 instances.
Session 5 probed whether the model actually *selects* good moves (see the probe
subsection below) and fixed two prompt bugs it exposed._

**Honest result (re-confirmed 2026-07-08, post prompt-fix): the LLM metaheuristic
now BEATS greedy FFD on 2 of 21 FFD-beatable instances and ties the other 19,
with `fallbacks=0` throughout.** Measured on the 21 instances (n∈{15,18,20,24})
where the GA proves FFD leaves a gap (ga < ffd), real qwen3:8b, move mode,
pop=6/gen=10/seed=0:

```
solver               mean_cost  mean_gap_pct  fallbacks  repairs  beats_ffd  runs
genetic_algorithm    5.857      0.0           0          0        21         21
llm_metaheuristic    6.762      16.32         0          22       2          21
simulated_annealing  6.81       17.11         0          0        1          21
greedy_ffd           6.857      17.90         0          0        0          21
```

**Re-confirmation delta.** The *original* n=21 sweep predated the two Experiment
#2 prompt fixes (`respond_with:"one_move"`; `_move_hints` scanning all bins, not
just the lightest) and showed a **pure tie** — `llm_metaheuristic` = `greedy_ffd`
at 17.90% gap, `beats_ffd=0`. Re-running the identical 21 instances/seed under the
fixed prompts, **two ties flipped to genuine wins** — `n18_s193` and `n20_s43`,
both 6 bins vs FFD's 7, `fallbacks=0` — lowering the mean gap 17.90% → 16.32%
(`beats_ffd` 0 → 2). The fix that mattered: the all-bins empty scan now surfaces a
redistributable *non-lightest* bin (and the neutral `respond_with` stops nudging
qwen toward illegal merges), so the search occasionally completes a swap→empty
escape it previously never landed. The other 19 still tie; s201 still ties at 7
(also tied under gen12/gen14/best-of-5 pre-fix — more compute alone did not crack
it). `fallbacks=0` on every row, so the 2 wins are trustworthy, not fallback
artefacts. `repairs` (22 total) is init-phase only — qwen's *assignment*-mode seed
proposals overflow and get repaired; the move phase never repairs (feasible by
construction). Still a modest result — 2/21 wins, and it loses to the GA (0% gap)
— but it is now a genuine win on some instances, not a pure tie.

**Why — the sharpened structural finding.** The FFD warm start is not just a
single-*merge* local optimum, it is a single-*move* one: across a 300-seed scan,
**every** FFD-beatable instance is escaped only by a two-step `swap`→`empty`
sequence — a single merge helps on 0 of them, and a single empty (redistribute
one bin) helps on 0 of them either. Reaching the optimum needs a cost-neutral
swap that reshuffles free space, *then* an empty that drops the count. The
operator set + search **can** do this: driven by the deterministic MockBackend
(systematic move selection) it beats FFD on **~half** the beatable instances
offline (13/26 at gen=14, seed 0; more with multiple seeds), s201 among them
(7→6). qwen3:8b lands this only rarely — post-fix it completes the swap→empty
escape on 2/21 (≈10%), far below the mock's ~50%; on the rest its swaps are
plausible but don't converge on the specific gap-opening one, so it plateau-walks
and ties. The state-aware prompt lifted engagement (on the s201 incumbent, from
proposing only overflowing merges — 0/10 legal — to using the right `swap`/`empty`
family, ~10–15 of 24 moves applied per solve), and the all-bins empty hint tipped
two instances over, but better move *selection* still isn't enough for most.

**Honest takeaway.** The move interface + richer operators are the right design:
output is always well-formed and every applied move is feasible by construction
(`fallbacks=0`, no format/feasibility failures). An 8B local model used as a
one-move-per-call operator largely inherits classical single-move local-search's
trap: on bin packing it mostly ties FFD, beating it on only 2/21 even after the
prompt fixes, and losing to the GA everywhere. This is a modest, trustworthy
result — 2 genuine wins, not a pure tie, but do **not** oversell it. The mechanism
ceiling (mock beats FFD on ~half the beatable set)
shows the limit is the model, not the framework.

### Operator probe: does qwen actually *select* good moves? (session 5)

The tie could mean the model reasons well but has nothing to improve, or that it
adds no intelligence and merely avoids harm. `examples/operator_probe.py`
separates these: it scores the move operator on states that are NOT local optima
(≥1 single bin-reducing move provably exists, by enumeration) against controls —
`greedy` (best single move, upper bound), `random_unif` (uniform legal move),
`random_fam` (uniform family then move), and the LLM in two prompt conditions:
`llm_hint` (the deployed prompt, which pre-computes and *hands* the model a legal
move) and `llm_raw` (bin loads + move menu only, no computed hints = the model's
raw reasoning). Metric: fraction of states where the chosen move removes ≥1 bin.

Two reproducible test sets, real qwen3:8b:

```
empty-improving set (40 states)      merge-improving set (25 states)
picker        hit_rate  rejected     picker        hit_rate  rejected
greedy         1.000       0         greedy         1.000       0
random_unif    0.075       -         random_unif    0.120       -
random_fam     0.500       -         random_fam     0.640       -
llm_hint       1.000       0         llm_hint       0.960       1
llm_raw        0.000      40         llm_raw        0.040      24
```

**Finding: qwen3:8b's raw move selection adds no intelligence — it is far *worse*
than random.** With hints removed it picks an improving move ~1/65 times
(0.000 / 0.040); the other ~98% are capacity-violating moves the code rejects. It
anchors on "merge two bins" and does not check that the loads fit — so it fails
even on the merge set where a legal improving merge exists. The deployed
operator's competence (0.96–1.0) comes **entirely from the code-computed hint**
that identifies a legal move and tells the model to emit it; the LLM is a
*transcriber* of the code's reasoning, not a move-reasoner. `fallbacks≈0`
throughout, so this isn't a parse artefact — the model genuinely emitted these
(illegal) moves.

**Two prompt bugs the probe exposed (now fixed):** (1) `_move_payload` shipped
`"respond_with": "merge"` in the JSON block — literally instructing the model to
emit a merge — which biased it toward merges regardless of the recommendation;
now `"one_move"`. (2) `_move_hints` only checked the *lightest* bin for
emptyability, so it wrongly reported "nothing emptyable" when another bin was
redistributable; now it scans all bins. **Both fixes were re-confirmed on the
n=21 FFD sweep (2026-07-08):** they moved the aggregate from a pure tie
(17.90% gap, 0 wins) to 16.32% gap with 2 genuine wins (see the re-confirmation
delta in the honest-result block above) — a small but real improvement, still
`fallbacks=0`. The structural swap→empty finding is unaffected (FFD packings still
have no *single* improving move; the 2 wins are multi-move escapes the search
completed).

### Model-scale probe: does raw move selection improve at 14B? (2026-07-09)

The 8B probe left one variable untested: is qwen's raw-selection failure a
*scale* limit or a *prompting* one? Re-ran `operator_probe.py` with **only
`--model` changed** (qwen3:8b → qwen3:14b, local Ollama, zero-cost), same
instances/seeds/prompts, both test sets. Full picker tables (`llm_raw` is the
scale-sensitive row; the rest are identical fixed baselines):

```
random/empty set (40 states)          merge set (25 states)
picker        8B→14B hit  8B→14B rej   picker        8B→14B hit  8B→14B rej
greedy (ub)   1.000 1.000   0    0     greedy (ub)   1.000 1.000   0    0
random_unif   0.075 0.075   –    –     random_unif   0.120 0.120   –    –
random_fam    0.500 0.500   –    –     random_fam    0.640 0.640   –    –
llm_hint      1.000 1.000   0    0     llm_hint      0.960 1.000   1    0
llm_raw       0.000 0.000  40   27     llm_raw       0.040 0.280  24    9
```

**Finding: scale fixed *legality* but not *selection* — this is the third
pre-registered fork.** Going 8B→14B roughly halved the illegal (capacity-
violating) moves on both sets — random `rejected` 40→27, merge 24→9 — so the
bigger model *does* reason better about whether loads fit. But the count-reducing
`hit_rate` stayed **below both chance baselines**: flat at **0.000** on the sparse
empty set (base rate 0.033 — even its now-legal moves are all neutral, never the
one `empty` that drops a bin), and up to **0.280** on the richer merge set but
still far under `random_fam`'s **0.640**. So 14B proposes legal moves more often,
yet still doesn't *rank* toward the one that removes a bin. `fallbacks=0`
throughout — genuine model output, not parse artefacts.

**Implication (do not overreach):** the open "model or method?" question does
**not** resolve to "just use a bigger model." One size step bought legality, not
selection — raw hit-rate is still sub-random. The next lever is the **raw
prompt**, not more scale: it should surface each bin's *remaining capacity* and
name the count-reducing target explicitly, since the model can now respect
capacity but isn't being shown the quantity that identifies the winning move. The
*deployed* operator is unaffected — `llm_hint` stays 0.96–1.0 because the code
hint already supplies exactly that; the gap is purely in unaided reasoning. A
32B/larger rerun is a cheap confirm but no longer the decisive one; the fork the
data landed in points at prompting.

### Raw-prompt capacity disclosure: does surfacing free space unblock selection? (2026-07-09)

The scale probe pointed at the raw prompt, so we changed **only the `hints=False`
(raw) prompt** — added each bin's *remaining capacity* as explicit numbers and
*named* the two count-reducing move types in general terms (merge if two loads sum
to <= cap; empty by redistributing a bin's items into others' gaps) — while
**deliberately not** enumerating which specific moves are legal or handing over a
move (that would collapse `llm_raw` into `llm_hint`). Deployed prompt untouched.
Re-ran both models, both sets, identical seeds:

```
random/empty set (40 states)          merge set (25 states)
picker        pre → post hit  rej      picker        pre → post hit  rej
llm_raw  8B   0.000 → 0.000  40→40     llm_raw  8B   0.040 → 0.160  24→21
llm_raw 14B   0.000 → 0.000  27→36     llm_raw 14B   0.280 → 0.640   9→ 7
random_fam (bar)     0.500              random_fam (bar)     0.640
```
(all other pickers unchanged: greedy 1.000, random_unif 0.075/0.120, llm_hint
1.000/0.96–1.0; `fallbacks=0` on every row.)

**Split finding — the information helped MERGE selection but NOT the EMPTY move;
the empty-only set stayed pinned at 0.000, so this is fork case #2.** On the
**merge** set, disclosure worked as hoped: 14B's raw hit-rate more than doubled
(0.280 → **0.640**, now exactly matching the `random_fam` bar) and 8B quadrupled
(0.040 → 0.160), with rejects down — so for *merges*, missing information really
was part of the bottleneck. But on the **empty-only** set — where the sole
improving family is `empty` (redistribute one bin) — **both models stayed at
0.000**, even though the new prompt explicitly names the empty move and hands over
per-bin free space. 14B's rejects there went *up* (27 → 36): told merges reduce
the count, it attempts more of them, but no two bins merge on this set, so they're
illegal. The model never reasons out the redistribute-a-whole-bin move regardless
of being told it exists and given the numbers.

**Implication:** for the `empty` move the wall is **reasoning, not information** —
emptying a bin is a multi-item packing sub-problem (simulate placing several items
into several bins' gaps), and neither 8B nor 14B will carry that out from a
description. This is exactly what the empty-only set isolates. Naming moves +
surfacing capacity is a genuine, cheap win for the *merge* family (14B now at the
chance bar) and worth keeping, but it does **not** unblock the count-dropping
`empty` that FFD-beatable instances actually require. Flag for rethink: the next
idea has to make the empty move *reachable by selection*, not just *nameable* —
e.g. offer a small enumerated set of already-computed candidate empties for the
model to choose among (still a genuine choice, not a handed-over answer), rather
than expecting it to derive the redistribution itself. Do not read the merge-set
gain as "prompting solved it": the move the benchmark needs is still unselected.

### Forced step-by-step reasoning on the raw empty move (2026-07-09)

Open question from the disclosure probe: is the empty-move wall "won't simulate"
(fixable by *forcing* the redistribution walk-through) or "can't simulate" (a
deeper wall)? Changed the **raw prompt only** to compel an explicit, plain-text
walk-through before the final move — for any `empty` considered, list each item of
the bin, name the specific destination bin, and confirm its remaining free space,
*then* emit the move. Prompt-only: no code proposes/verifies/ranks; the probe
still merely scores the final move. Deployed prompt untouched. Empty set, both
models, identical seeds (controls all matched the baseline exactly — clean run):

```
random/empty set (40 states), llm_raw:   pre-forcing → post-forcing (hit / rej)
  8B    0.000 (rej 40)  →  0.375 (rej 25)
  14B   0.000 (rej 36)  →  0.000 (rej 40)
(controls unchanged: greedy 1.000, random_unif 0.075, random_fam 0.500, llm_hint 1.000)
```

**The metric split is real but the "forcing worked" reading is FALSE — the walk-
through never happened.** Inspecting responses (and a full 40-state 8B scan)
settles the mechanism: with `think:false`, **both models ignored the walk-through
instruction and emitted a bare `{"empty": b}`** — 8B wrote prose on **0 / 40**
states, and its family shifted to `empty` on **40 / 40**. So what the forcing
prompt actually did was *bias both models to the `empty` family* (its emphasis on
emptying), not induce any reasoning. 8B's unverified empty-target guesses then
happened to be feasible **15 / 40 = 0.375**; 14B's were feasible **0 / 40** (3/3
sampled responses were likewise bare `{"empty": b}`, all illegal per the full
probe's 40 rejects). Neither model simulated the redistribution — 8B just guesses
a legal target more often than 14B on this set. `fallbacks=0` throughout; the
moves were cleanly parsed, so this is genuine model output, not a parse artefact.

**Verdict: fork case #2 (the deeper wall), not case #1.** Compelling the model to
reason did not make it reason — it declined the walk-through and emitted an
unchecked empty target. The apparent 8B "win" is prompt-induced family bias plus
luck (37.5% of blind empty guesses are legal), and it is fragile: the *larger*
model guesses worse (0%), the opposite of a reasoning improvement. Also note the
task-flagged pattern in its strongest form — not "reasons then ignores its
conclusion," but *refuses to reason at all and answers anyway*. One honest
confound: the probe runs `think:false` (project default, to avoid qwen3 thinking-
transcript timeouts), so this tested *forced visible* reasoning; whether
`think:true` internal reasoning would help is a separate, untested mechanism (and
carries the timeout risk the project deliberately avoids). The result points at an
**external feasibility check** (compute which bins are actually emptyable and let
the model *choose among* them), not at more prompting — a bin's redistributability
is exactly the sub-problem the model won't do inline even when ordered to.

**Next steps, highest-leverage first:**
- ~~A larger local model rerun of `operator_probe.py`~~ **(done 2026-07-09:** 14B
  halved illegal moves but raw hit-rate stayed sub-random — 0.000 empty / 0.280
  merge, both under `random_fam` — see the model-scale probe above). The scale
  question is answered: **more scale is not the selection fix.**
- ~~Prompt the raw operator with remaining capacity~~ **(done 2026-07-09:** helped
  MERGE selection — 14B raw 0.280 → 0.640, at the `random_fam` bar — but the
  empty-only set stayed at 0.000; see the capacity-disclosure probe above). The
  `empty` move is the wall, and it's a *reasoning* wall, not information.
- **Make the `empty` move selectable, not derivable.** Two probes now agree: the
  disclosure probe (naming + free space) left the empty-only set at 0.000, and the
  forced-reasoning probe showed the model *declines to simulate at all* (0/40 walk-
  throughs, emits a bare unchecked `{"empty": b}`) — so neither more information nor
  a compelled walk-through unblocks it. Next probe: precompute a short menu of
  candidate `empty` targets (the bins that CAN be redistributed) and have the model
  *choose one* — a genuine selection among real options, not a
  handed-over answer (stays inside the zero-fake rule, like `random_fam` picking a
  family). Measure raw hit-rate on the empty-only set: does choosing-from-a-menu
  clear `random_fam` where deriving-from-scratch flatlined?
- ~~Re-confirm the FFD tie under the fixed prompt~~ **(done 2026-07-08:** the
  fixes turned the pure tie into 2/21 wins, 17.90% → 16.32% gap, `fallbacks=0`).
- **Don't hand qwen the answer.** It is tempting to precompute the winning
  swap→empty in code and have the model "pick" it, but that fakes an LLM win
  (the zero-fake rule). Any next step must keep the model genuinely choosing —
  and the probe shows that today the *deployed* operator already leans hard on
  code-computed hints, so be honest about how much is model vs. prompt.
- **Second problem domain** (TSP/knapsack): bin packing's FFD is an unusually
  hard baseline (a strong single-move local optimum). A domain where the greedy
  baseline is weaker may show the LLM operator in a better light.

**Runners:** `examples/bench_beatable.py` restricts to the FFD-beatable
instances (where `ga < ffd`) and prints per-instance + aggregate tables with the
`fallbacks`/`repairs` columns and a `beats_ffd` count. `--backend ollama` gives
the real qwen3:8b numbers (ties FFD, 0 wins); `--backend mock` gives the
mechanism ceiling (beats FFD on ~half — the framework is capable, the 8B model is
the limit). `examples/operator_probe.py [--set random|merge]` isolates the
model's move-selection quality vs random/greedy controls with hints on/off (the
session-5 result above). `examples/quick_bench.py --backend ollama` still does a
single instance vs all baselines.
