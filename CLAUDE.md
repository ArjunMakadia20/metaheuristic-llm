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
- `ModificationAgent` — the LLM local-search move. Its prompt hands the model
  explicit **per-bin loads + free space**, the merge rule (two bins whose loads
  sum ≤ capacity combine into one), a worked example, and demands strict JSON —
  so a small model reasons about consolidation instead of echoing input.
- `RepairAgent` — **feasibility-preserving**: evicts items only from
  over-capacity bins (largest-first) and first-fit-decreasing re-places them,
  leaving already-feasible bins intact, so a near-miss consolidation is patched
  rather than discarded. Always terminates feasible.

`_parse_assignment` is defensive (whole-text JSON → balanced-brace scan →
bare-list fallback; coerces integral floats / quoted digits; rejects bools and
echoed sizes). It returns `None` on failure; callers **log a visible WARNING and
tag `meta["fallback"]`** rather than silently substituting a heuristic.

`LLMMetaheuristic` (`solvers/llm_solver.py`) is the solver under study: an
evolutionary loop where the mutation operator is `ModificationAgent`. Two
supporting mechanisms make an 8B local model competitive:
- **Warm start** — the population is seeded with a deterministic FFD packing
  (`_warm_start`), so the solver never finishes worse than greedy and the modify
  operator refines a strong incumbent. Any result *below* greedy is
  attributable to the model, not the seed.
- **Elitist refinement** — a refined child replaces its parent only if strictly
  better and feasible, so the warm-started incumbent survives and the model gets
  a fresh consolidation attempt every generation.

`stats["fallbacks"]`/`["repairs"]` are the **trust surface**: a `--ollama` run
with `fallbacks=0` provably used the model for every accepted solution. The
benchmark table (`benchmark/harness.py`) surfaces both columns.

## Adding a new problem type

Subclass `Problem` in `problems/<name>.py` implementing the five abstract
methods. If the solution `repr` is a list of ints, `classical.py`'s GA/SA work
unmodified; `GreedySolver` and `_warm_start` special-case `bin_packing` (they
call `_first_fit`) and need a branch for a new problem's construction heuristic.

## Current state / next steps

_Updated 2026-07-07 (session 3: move-based operator). Branches: `main` has the
core work (thinking-mode fix, modify-agent consolidation) + merged docs (README,
`quick_bench.py`). This session is on **`move-based-operator`** — NOT merged,
under review._

**The move-based modify operator is implemented and default.**
`ModificationAgent(mode="move")` has the model return one tiny move —
`{"merge": [i, j]}` or `{"move": {"item": k, "to": j}}` — which is validated
against capacity and applied in code, so **feasibility is guaranteed by
construction**. `mode="assignment"` (re-emit the whole vector) is kept for the
ablation. `LLMMetaheuristic(modify_mode=...)` threads the mode, uses plateau
acceptance in move mode (accept any non-worsening feasible move — a single move
rarely *strictly* cuts the bin count), and reports `moves_applied`/`moves_rejected`.

**Result on n=18/seed=201 (greedy=7, optimum=6), real qwen3:8b, pop=6/gen=8:**
- LLM **ties greedy at 7** (both seeds), `fallbacks=0` — qwen emitted a
  well-formed, parseable move on **every** call (22/22 per solve); ~1–2 moves
  applied, ~14–15 rejected in-code per solve.
- **What the move interface FIXED:** in `assignment` mode qwen overflowed on
  every full-vector emission (`repairs=16/16`, useless 18-bin outputs earlier).
  In `move` mode the output always parses and every *applied* move is feasible by
  construction. The format/feasibility problem is solved — this is a real,
  demonstrated improvement over the assignment interface.
- **Why it still ties (probe, 12 modify calls on the FFD warm start): 12/12
  `rejected:exceeds_capacity`.** qwen behaves sensibly — it proposes real merges
  of real bin pairs — but every pair exceeds capacity, and the code correctly
  rejects them.

**Why 6 is unreachable here — a STRUCTURAL finding, not a model failure:**
The FFD warm start is a **strict single-move local optimum**. Verified
exhaustively: across n∈{10..24}, seeds 100–399, every instance where greedy beats
the lower bound has **zero** mergeable bin pairs and **zero** movable orphans
(a one-item bin whose item fits elsewhere). This is structural — FFD opens a new
bin only when leftover items fit nowhere, so by construction no single merge or
item-move improves its output. On s201 the light bin holds one item of size 18
and the largest free space elsewhere is 16, so it can't be relocated at all.
Reaching 6 needs *simultaneous multi-bin* rearrangement (what SA/GA do over
thousands of moves) — beyond a one-move-per-call operator.

**Honest takeaway:** an LLM-as-single-move-operator inherits the same
local-optimum limits as classical single-move local search. Better move
*selection* (the LLM's strength) doesn't help when *no* improving move exists.
The move interface is still the right call — it makes the model's output reliably
well-formed and feasible — but beating greedy needs richer moves or metaheuristic
escape.

**Next steps, highest-leverage first:**
- **Compound "dissolve" move**: let the model name ONE bin to dissolve; code
  evicts its items and re-places them via first-fit into others, allowing a small
  item to be swapped out to make room (a 2-item exchange a single move can't
  express). Escapes the FFD local optimum while keeping "LLM picks the target,
  code guarantees feasibility." Most promising path to actually beating greedy.
- **Metaheuristic escape**: SA-style occasional uphill acceptance, random
  restarts, or a non-FFD warm start, so the operator isn't trapped at FFD.
- **Fairer operator benchmark**: the move operator *does* consolidate suboptimal
  packings (unit-tested); benchmark it as "improve a random k-bin packing," not
  only "beat FFD," to show its value where improving moves exist.

**Runners:** `examples/quick_bench.py --backend ollama --modify-mode {move,assignment}`
compares the two operators on one instance (defaults n=18/seed=201; params
`--n`, `--instance-seed`, `--seeds`, `--pop`, `--gen`). The full suite
(`run_benchmark.py --sizes 15 25 40`) is ~200 LLM calls — prefer quick_bench.
