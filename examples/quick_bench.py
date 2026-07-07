"""Focused single-instance benchmark for fast before/after comparisons.

Where ``run_benchmark.py`` sweeps a suite, this runs every solver on ONE
bin-packing instance so you can iterate quickly on the LLM operator and see a
clean comparison against the classical baselines. It defaults to n=18,
instance-seed=201 — an instance where greedy first-fit-decreasing provably
leaves a gap (lower bound 6, greedy uses 7), so there is headroom for the LLM
to beat the baseline.

Zero-cost: only the offline ``MockBackend`` and the local ``OllamaBackend`` can
run (there is no paid path). Ollama must be serving the model locally.

Examples:
    python examples/quick_bench.py                        # mock, n=18 seed=201
    python examples/quick_bench.py --backend ollama       # local qwen3:8b
    python examples/quick_bench.py --n 24 --instance-seed 213 --seeds 0 1 2
    python examples/quick_bench.py --backend ollama --pop 4 --gen 3   # faster
"""

from __future__ import annotations

import argparse
import time

from mhllm import (
    GeneticAlgorithm,
    GreedySolver,
    LLMMetaheuristic,
    MockBackend,
    SimulatedAnnealing,
    random_instance,
)
from mhllm.benchmark import format_table, run_benchmark, summarize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--backend",
        choices=["mock", "ollama"],
        default="mock",
        help="mock = offline heuristic (default); ollama = local qwen3:8b.",
    )
    parser.add_argument("--model", default="qwen3:8b", help="Ollama model name.")
    parser.add_argument("--n", type=int, default=18, help="Number of items in the instance.")
    parser.add_argument(
        "--instance-seed",
        type=int,
        default=201,
        help="Seed that generates the instance (item sizes).",
    )
    parser.add_argument("--capacity", type=float, default=100.0, help="Bin capacity.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1],
        help="Solver seeds to average over.",
    )
    parser.add_argument("--pop", type=int, default=6, help="LLM population size.")
    parser.add_argument("--gen", type=int, default=8, help="LLM generations.")
    parser.add_argument(
        "--modify-mode",
        choices=["move", "assignment"],
        default="move",
        help="LLM modify operator: 'move' (one validated move) or 'assignment' "
        "(re-emit the whole vector). Default move.",
    )
    args = parser.parse_args()

    if args.backend == "ollama":
        from mhllm import OllamaBackend

        backend = OllamaBackend(model=args.model)
    else:
        backend = MockBackend()

    problem = random_instance(args.n, capacity=args.capacity, seed=args.instance_seed)
    name = f"bp_n{args.n}_s{args.instance_seed}"
    instances = {name: problem}
    solvers = [
        GreedySolver(),
        SimulatedAnnealing(),
        GeneticAlgorithm(),
        LLMMetaheuristic(
            backend=backend, pop_size=args.pop, generations=args.gen, modify_mode=args.modify_mode
        ),
    ]

    print(
        f"Backend: {backend.name}  pop={args.pop} gen={args.gen} "
        f"modify_mode={args.modify_mode} seeds={args.seeds}"
    )
    print(f"Instance {name}: n={problem.instance.n} lower_bound={problem.lower_bound():.0f}\n")

    t = time.perf_counter()
    records = run_benchmark(solvers, instances, seeds=args.seeds)
    rows = summarize(records)
    print(format_table(rows))
    print(f"\nLower bound = ceil(sum(sizes)/capacity). Gap is vs. that bound.")
    print(f"total wall: {time.perf_counter() - t:.1f}s")


if __name__ == "__main__":
    main()
