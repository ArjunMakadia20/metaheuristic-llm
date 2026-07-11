# mhllm — LLM-Guided Metaheuristics for Combinatorial Optimization

[![CI](https://github.com/ArjunMakadia20/metaheuristic-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/ArjunMakadia20/metaheuristic-llm/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
![Tests](https://img.shields.io/badge/tests-73%20passing-brightgreen)
![Cost](https://img.shields.io/badge/cost-%240%20(local%20only)-success)

A reusable library where **LLM agents generate, mutate, and repair** candidate
solutions to hard combinatorial problems, benchmarked rigorously against
classical baselines (greedy heuristics, genetic algorithms, simulated
annealing).

The design mirrors the agent-based optimization paradigm: an
**initialization agent** seeds a diverse solution pool, a **modification agent**
refines incumbents (an LLM analogue of a local-search move), and a **repair
agent** restores feasibility. The metaheuristic loop wraps these into an
evolutionary search.

> Built by Arjun Makadia as an extension of undergraduate research on applying
> LLMs to agent-based optimization.

## Why this exists

Classical metaheuristics rely on hand-designed operators. The open research
question this library is built to explore: **can an LLM act as a general-purpose
mutation/repair operator, and when is that worth the token cost?** The harness
is designed to answer that honestly — multiple seeds, optimality gaps against a
valid lower bound, feasibility rates, and wall-clock time.

## Key design choices

- **Runs offline by default.** A `MockBackend` produces valid, parseable output
  via a local heuristic, so the *entire* pipeline — agents, parsing, repair,
  benchmarking — is testable with no API key and no cost.
- **Real models run locally and free.** `OllamaBackend` drives a model served
  by Ollama on your own machine (default `qwen3:8b`), so switching from the mock
  to a real model adds no cost and no external dependency.
- **Problem-agnostic core.** Solvers and agents are written against abstract
  `Problem`/`Solution` interfaces. Adding TSP, VRP, or job-shop scheduling means
  subclassing `Problem`, not rewriting the search.
- **Honest benchmarking.** Gaps are measured against a valid lower bound, over
  multiple seeds, with feasibility tracked separately from cost — and a
  `fallbacks` counter makes it visible when a run silently degraded to a
  heuristic instead of using the model.

## Zero-cost by design

Two backends can run, and both are free:

- **`MockBackend`** — offline. Runs a local first-fit-decreasing heuristic and
  emits output in the exact JSON shape a real model would, so the full pipeline
  is exercised in CI with no network access.
- **`OllamaBackend`** — a real model served locally by [Ollama](https://ollama.com)
  (default `qwen3:8b`) on `localhost:11434`. No API key, no billing, nothing
  leaves the machine.

`AnthropicBackend` is included **only as a design illustration** of how a hosted
API would slot into the same `LLMBackend.complete` interface. Its constructor
raises `RuntimeError`, so it can never be instantiated and no paid path is
reachable from the library or the CLI.

## Install

```bash
git clone https://github.com/ArjunMakadia20/metaheuristic-llm.git
cd metaheuristic-llm
pip install -e ".[dev]"
```

## Run the benchmark

Offline (MockBackend, no external services — this is what CI runs):

```bash
python examples/run_benchmark.py        # full default suite (n = 15, 25, 40)
python examples/quick_bench.py mock     # one focused instance (n=18, seed=201)
```

With a real local model (Ollama, still zero-cost):

```bash
ollama pull qwen3:8b                     # one-time model download
python examples/quick_bench.py ollama    # qwen3:8b on the focused instance
```

### Results (real qwen3:8b — honest, no cherry-picking)

Most random bin-packing instances are solved optimally by greedy FFD, so the
honest test is the **FFD-beatable** subset: the 21 instances (n ∈ {15,18,20,24})
where the genetic algorithm proves FFD leaves a gap. Real qwen3:8b, move mode,
`pop=6, gen=10` (`examples/bench_beatable.py --backend ollama`):

```
solver               mean_cost  mean_gap_pct  fallbacks  repairs  beats_ffd  runs
genetic_algorithm    5.857      0.0           0          0        21         21
simulated_annealing  6.81       17.11         0          0        1          21
greedy_ffd           6.857      17.9          0          0        0          21
llm_metaheuristic    6.857      17.9          0          19       0          21
```

**The LLM metaheuristic ties greedy FFD — it does not beat it — on every one of
these instances, with `fallbacks=0` throughout.** It matches SA and loses to the
GA. `fallbacks=0` means the model genuinely produced every accepted solution, so
the tie is trustworthy rather than a safe-fallback faking a number. The move
interface (the model emits one validated-in-code move — `merge`/`empty`/`swap`/
`move`) makes every proposal well-formed and feasible by construction, which
*fixed* the earlier failure mode (full-vector re-assignments that overflowed),
but an 8B model used as a one-move-per-call operator can't reliably plan the
multi-bin `swap`→`empty` escape these instances require.

That the escape is *findable* is shown offline: the same operator + search driven
by a deterministic move-picker (`--backend mock`) beats FFD on roughly half the
beatable set — so the limit here is the 8B model, not the framework. This is a
real negative result, reported as such; see the "current state" note in
`CLAUDE.md`.

### Does the LLM actually reason about moves?

The tie above raises a sharper question, so a controlled probe
(`examples/operator_probe.py`) isolates it: it scores the model's **raw** move
selection — bin loads and the move menu only, no code-computed hint — against
random baselines, on states where an improving move provably exists. Every result
below is `fallbacks=0`, i.e. genuine model output.

- **The deployed operator's competence is the code's, not the model's.** With the
  code-computed hint in place the operator picks an improving move ~96–100% of the
  time; strip the hint and raw selection drops *below* random. The model is
  largely transcribing a move the code already found.
- **Scale buys legality, not selection.** Going 8B → 14B roughly halves the
  capacity-violating moves the model proposes, but it does not pick better ones —
  and on the count-reducing "empty a bin" move the larger model does *worse*.
- **Information isn't the bottleneck for the hard move.** Given per-bin free space
  *and* told the "empty" move exists, the model still never selects it; when
  *compelled* to write out the redistribution step by step first, both models
  refuse and emit an unchecked answer anyway. Emptying a bin is an embedded
  feasibility sub-problem the model won't simulate on demand — tested under
  `think:false` (forced *visible* reasoning); native `think:true` reasoning is
  untested.

## Library usage

```python
from mhllm import BinPacking, BinPackingInstance, LLMMetaheuristic, MockBackend

problem = BinPacking(BinPackingInstance(sizes=[40, 60, 30, 70, 50, 20], capacity=100))
result = LLMMetaheuristic(backend=MockBackend()).solve(problem, seed=0)
print(result.cost, result.best.repr, result.stats)

# Same solver, real local model — just swap the backend:
# from mhllm import OllamaBackend
# result = LLMMetaheuristic(backend=OllamaBackend(model="qwen3:8b")).solve(problem, seed=0)
```

## Architecture

```
src/mhllm/
├── problems/      Problem/Solution ABCs + bin packing (add TSP/VRP here)
├── solvers/       Solver ABC, classical baselines, LLM metaheuristic
├── agents/        LLM backend (mock + Ollama), init/modify/repair agents
└── benchmark/     Multi-seed harness, gap/feasibility metrics, trust counters
```

## Tests

```bash
pytest -q   # 73 tests, all offline (no Ollama or network needed)
```

## Roadmap

- [x] Structured move-based modify operator (`merge`/`empty`/`swap`/`move`, each
      validated and applied in code) — every proposal is now well-formed and
      feasible by construction (`fallbacks=0`); it ties FFD on qwen3:8b
- [x] Larger local model (14B via Ollama) — tested; scale improves move
      *legality*, not *selection*, and does not clear the empty-move wall. See the
      operator-probe findings above
- [ ] Test whether native `think:true` internal reasoning clears the empty-move
      wall that forced *visible* reasoning did not
- [ ] Add TSP and job-shop scheduling problems
- [ ] Add an OR-Tools baseline for an exact/near-exact reference point
- [ ] Convergence plots (cost vs. iteration) from `SolveResult.history`
- [ ] Ablations: LLM init only vs. LLM modify only vs. both
- [ ] Token-budget vs. solution-quality Pareto analysis
- [ ] Write up results as a short workshop paper

## License

[Apache License 2.0](LICENSE)
