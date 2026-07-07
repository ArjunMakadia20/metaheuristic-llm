"""Run all solvers on a suite of bin-packing instances and print a summary.

Offline by default (MockBackend). To use a real (but still free & local) model:

    ollama pull qwen3:8b
    python examples/run_benchmark.py --ollama

This project is deliberately zero-cost: the only backends that can run are
MockBackend (offline) and OllamaBackend (local). The paid Anthropic path is
intentionally disabled, so there is no --real flag.

Note: the mock LLM uses a first-fit-decreasing heuristic, so its numbers are a
*floor* on what a real model can do, not a ceiling. The interesting research
question is how much a real local model improves over these baselines — run
--ollama to find out.
"""

from __future__ import annotations

import argparse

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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ollama",
        action="store_true",
        help="Use a local model via Ollama (zero cost, private). Default model qwen3:8b.",
    )
    parser.add_argument("--model", default="qwen3:8b", help="Ollama model name.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[15, 25, 40])
    args = parser.parse_args()

    # Only two backends can ever run: local Ollama or the offline mock. The paid
    # Anthropic backend is intentionally disabled (see agents/backend.py), so
    # there is deliberately no CLI path to it.
    if args.ollama:
        from mhllm import OllamaBackend

        backend = OllamaBackend(model=args.model)
    else:
        backend = MockBackend()

    instances = {
        f"bp_n{n}": random_instance(n, capacity=100.0, seed=100 + n) for n in args.sizes
    }

    solvers = [
        GreedySolver(),
        SimulatedAnnealing(),
        GeneticAlgorithm(),
        LLMMetaheuristic(backend=backend),
    ]

    print(f"Backend: {backend.name}")
    print(f"Instances: {', '.join(instances)}\n")

    records = run_benchmark(solvers, instances, seeds=[0, 1, 2])
    rows = summarize(records)
    print(format_table(rows))
    print("\nLower bound = ceil(sum(sizes)/capacity). Gap is vs. that bound.")


if __name__ == "__main__":
    main()
