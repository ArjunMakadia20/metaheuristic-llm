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

_Updated 2026-07-07. History: `main` holds the core code work — (1) the Ollama
thinking-mode fix + zero-cost + trust/parse hardening, (2) the modify-agent
consolidation work, plus the initial CLAUDE.md. The `dev` branch adds this
session's docs-only commits (README refresh, `examples/quick_bench.py`, this
note) and is not yet merged to main. Do new work on `dev`._

**Where things stand (benchmarked on n=18, seed=201 — greedy=7, optimum=6, GA
finds 6):**
- Before: with thinking mode on, a `--ollama` run **crashed** (call > 120s
  socket timeout, `TimeoutError` uncaught). Unusable.
- After the thinking fix (old prompt): runs fine (~9s/call, `fallbacks=0`) but
  the LLM produced **18 bins** (one item per bin) — feasible but useless.
- After the modify-agent work (warm start + bin-load prompt + elitism +
  preserving repair): the LLM **ties greedy at 7.0** with a guaranteed floor
  and `fallbacks=0` (model used for every call).
- Raising generations did NOT break the tie: pop=6/gen=8 gives 16 modify
  attempts/solve and still lands 7.0, with `repairs=16` — i.e. **every** modify
  call overflowed and was pulled back to 7. qwen3:8b reliably makes packing
  errors when re-emitting all 18 assignments, so it never lands a feasible 6.
  More attempts of the same interface won't help — don't re-run that.

This is a solid "competitive-with greedy" prototype (never worse, model
genuinely engaged). Reaching 6 needs a different interface, not more compute.

**Next steps (good for a fresh session), highest-leverage first:**
- **Move-based modify** (the real fix): have the model output just the two bin
  indices to merge (tiny, low-error output like `{"merge": [i, j]}`) instead of
  a full 18-int assignment; validate `load[i]+load[j] <= capacity` and apply the
  merge in code. Guarantees feasibility and sidesteps the model's arithmetic
  errors, while keeping "LLM as the operator" (it chooses the move). This is the
  path from tie → genuine win on s201.
- Then sweep instances/seeds to characterize *when* it beats greedy (goal is
  "on some instances," not universally).
- `InitializationAgent`'s raw LLM proposals are weak (the FFD warm start is
  carrying the floor); prompt it with the same load/merge framing or seed it
  with randomized-FFD variants.
- Wire `SolveResult.history` into a convergence plot (roadmap item).

**Benchmark runner:** `examples/quick_bench.py` (promoted from the old session
scratchpad) runs every solver on one instance for fast before/after work:
`python examples/quick_bench.py --backend ollama` defaults to n=18/seed=201.
Parameterized by `--n`, `--instance-seed`, `--seeds`, `--pop`, `--gen`. The full
default suite (`run_benchmark.py --sizes 15 25 40`, 3 seeds) is ~200 LLM calls
and takes many minutes even with the thinking fix, so prefer quick_bench for
iteration.
