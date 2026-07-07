# mhllm — LLM-Guided Metaheuristics for Combinatorial Optimization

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

### Results (real qwen3:8b, n = 18, seed = 201)

This instance has a lower bound of 6 and is one where greedy first-fit-decreasing
leaves a gap (it uses 7 bins; an optimal packing uses 6). Run over 2 seeds with
`pop_size=6, generations=8`:

```
solver               mean_cost  mean_gap_pct  feasible_rate  mean_time_s  fallbacks  repairs  runs
genetic_algorithm    6.0        0.0           1.0            0.023        0          0        2
simulated_annealing  6.5        8.33          1.0            0.019        0          0        2
greedy_ffd           7.0        16.67         1.0            0.000        0          0        2
llm_metaheuristic    7.0        16.67         1.0            97.2         0          16       2
```

The LLM modify-operator (qwen3:8b with thinking mode disabled) currently **ties
the greedy baseline and never does worse** — a first-fit-decreasing warm start
guarantees the floor, so any result *below* greedy is attributable to the model.
`fallbacks=0` confirms every accepted solution came from a parsed model response
(the model was genuinely used, not silently replaced by a heuristic), and
`repairs>0` shows the model is actively *attempting* to consolidate bins — its
proposals overflow capacity and are repaired back to feasibility. Beating greedy
is the current open work; see the "current state / next steps" note in
`CLAUDE.md`.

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
pytest -q   # 33 tests, all offline (no Ollama or network needed)
```

## Roadmap

- [ ] Structured move-based modify operator (`{"merge": [i, j]}`) so the model
      reliably beats greedy instead of overflowing on full re-assignments
- [ ] Add TSP and job-shop scheduling problems
- [ ] Add an OR-Tools baseline for an exact/near-exact reference point
- [ ] Convergence plots (cost vs. iteration) from `SolveResult.history`
- [ ] Ablations: LLM init only vs. LLM modify only vs. both
- [ ] Token-budget vs. solution-quality Pareto analysis
- [ ] Write up results as a short workshop paper

## License

MIT
