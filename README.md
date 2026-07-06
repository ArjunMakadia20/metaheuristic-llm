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
  benchmarking — is testable with no API key and no cost. Swap in
  `AnthropicBackend` with one line to use a real model.
- **Problem-agnostic core.** Solvers and agents are written against abstract
  `Problem`/`Solution` interfaces. Adding TSP, VRP, or job-shop scheduling means
  subclassing `Problem`, not rewriting the search.
- **Honest benchmarking.** Gaps are measured against a valid lower bound, over
  multiple seeds, with feasibility tracked separately from cost.

## Install

```bash
git clone https://github.com/USERNAME/metaheuristic-llm.git
cd metaheuristic-llm
pip install -e ".[dev]"
```

## Run the benchmark (offline, no API key)

```bash
python examples/run_benchmark.py
```

```
solver               mean_cost  mean_gap_pct  feasible_rate  mean_time_s
greedy_ffd           8.667      0.0           1.0            0.0
llm_metaheuristic    8.667      0.0           1.0            0.0017
genetic_algorithm    8.889      2.78          1.0            0.0259
simulated_annealing  9.111      4.63          1.0            0.0232
```

The mock backend uses first-fit-decreasing, so its numbers are a **floor**, not
a ceiling. The research payoff is measuring how far a real model moves above
these baselines.

## Run with a real model

```bash
pip install anthropic
export ANTHROPIC_API_KEY=sk-...
python examples/run_benchmark.py --real
```

## Library usage

```python
from mhllm import BinPacking, BinPackingInstance, LLMMetaheuristic, MockBackend

problem = BinPacking(BinPackingInstance(sizes=[40, 60, 30, 70, 50, 20], capacity=100))
result = LLMMetaheuristic(backend=MockBackend()).solve(problem, seed=0)
print(result.cost, result.best.repr, result.stats)
```

## Architecture

```
src/mhllm/
├── problems/      Problem/Solution ABCs + bin packing (add TSP/VRP here)
├── solvers/       Solver ABC, classical baselines, LLM metaheuristic
├── agents/        LLM backend (mock + Anthropic), init/modify/repair agents
└── benchmark/     Multi-seed harness, gap/feasibility metrics, tables
```

## Tests

```bash
pytest -v   # 12 tests, all offline
```

## Roadmap

- [ ] Add TSP and job-shop scheduling problems
- [ ] Add an OR-Tools baseline for an exact/near-exact reference point
- [ ] Convergence plots (cost vs. iteration) from `SolveResult.history`
- [ ] Ablations: LLM init only vs. LLM modify only vs. both
- [ ] Token-budget vs. solution-quality Pareto analysis
- [ ] Write up results as a short workshop paper

## License

MIT
