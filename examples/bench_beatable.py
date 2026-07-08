"""Benchmark the LLM metaheuristic against the classical baselines on the
FFD-*beatable* instances — the honest hard test.

Most random bin-packing instances are already solved optimally by greedy FFD, so
averaging over them hides whether the LLM adds anything. This runner restricts to
instances where the genetic algorithm proves FFD leaves a gap (ga < ffd), i.e.
where there is real headroom to beat greedy, and reports per-instance and
aggregate results with the trust columns (`fallbacks`, `repairs`) on every row.

Zero-cost: only the offline ``MockBackend`` and the local ``OllamaBackend`` run.
With ``--backend ollama`` you get the real qwen3:8b numbers; with ``mock`` you get
the *mechanism ceiling* (systematic move selection), which is much stronger than
the 8B model — the gap between them is the honest measure of the model's limit.

Examples:
    python examples/bench_beatable.py --backend mock                 # fast, offline ceiling
    python examples/bench_beatable.py --backend ollama --sizes 18    # real qwen3:8b, n=18 only
    python examples/bench_beatable.py --backend ollama --gen 12 --samples 3
"""

from __future__ import annotations

import argparse
import statistics
import time

from mhllm import (
    GeneticAlgorithm,
    GreedySolver,
    LLMMetaheuristic,
    MockBackend,
    SimulatedAnnealing,
    random_instance,
)


def find_beatable(sizes: list[int], seeds: range) -> list[tuple[int, int]]:
    """Instances (n, seed) where the GA beats FFD — the ones worth testing."""
    out = []
    for n in sizes:
        for s in seeds:
            prob = random_instance(n, capacity=100.0, seed=s)
            ffd = GreedySolver().solve(prob).cost
            ga = GeneticAlgorithm().solve(prob, seed=0).cost
            if ga < ffd:
                out.append((n, s))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", choices=["mock", "ollama"], default="mock")
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--sizes", type=int, nargs="+", default=[15, 18, 20, 24])
    ap.add_argument("--scan-seeds", type=int, default=300,
                    help="How many instance seeds to scan for beatable instances.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="Solver seeds.")
    ap.add_argument("--pop", type=int, default=6)
    ap.add_argument("--gen", type=int, default=10)
    ap.add_argument("--samples", type=int, default=1, help="Best-of-N move sampling.")
    ap.add_argument("--sideways", choices=["plateau", "concentrate"], default="concentrate")
    args = ap.parse_args()

    backend = MockBackend()
    if args.backend == "ollama":
        from mhllm import OllamaBackend
        backend = OllamaBackend(model=args.model)

    beatable = find_beatable(args.sizes, range(args.scan_seeds))
    print(f"Backend: {backend.name}  pop={args.pop} gen={args.gen} "
          f"samples={args.samples} sideways={args.sideways} seeds={args.seeds}")
    print(f"Found {len(beatable)} FFD-beatable instances in sizes {args.sizes}\n")

    header = f"{'instance':11s} {'lb':>3} {'ffd':>4} {'sa':>4} {'ga':>4} {'llm':>4}  {'fb':>3} {'rp':>3}  result"
    print(header)
    print("-" * len(header))

    per_solver: dict[str, list[float]] = {k: [] for k in
                                           ("greedy_ffd", "simulated_annealing", "genetic_algorithm", "llm_metaheuristic")}
    lbs, fb_total, rp_total, wins, ties = [], 0, 0, 0, 0
    t0 = time.perf_counter()
    for n, s in beatable:
        prob = random_instance(n, capacity=100.0, seed=s)
        lb = int(prob.lower_bound())
        ffd = int(GreedySolver().solve(prob).cost)
        sa = int(SimulatedAnnealing().solve(prob, seed=0).cost)
        ga = int(GeneticAlgorithm().solve(prob, seed=0).cost)
        # LLM: best over the requested solver seeds.
        best_cost, fb, rp = 1e9, 0, 0
        for sd in args.seeds:
            res = LLMMetaheuristic(backend=backend, pop_size=args.pop, generations=args.gen,
                                   modify_mode="move", sideways=args.sideways,
                                   samples_per_move=args.samples).solve(prob, seed=sd)
            if res.cost < best_cost:
                best_cost, fb, rp = res.cost, int(res.stats["fallbacks"]), int(res.stats["repairs"])
        llm = int(best_cost)

        per_solver["greedy_ffd"].append(ffd)
        per_solver["simulated_annealing"].append(sa)
        per_solver["genetic_algorithm"].append(ga)
        per_solver["llm_metaheuristic"].append(llm)
        lbs.append(lb)
        fb_total += fb
        rp_total += rp
        tag = "LLM BEATS FFD" if llm < ffd else ("tie ffd" if llm == ffd else "WORSE THAN FFD")
        wins += llm < ffd
        ties += llm == ffd
        print(f"n{n}_s{s:<7d} {lb:3d} {ffd:4d} {sa:4d} {ga:4d} {llm:4d}  {fb:3d} {rp:3d}  {tag}")

    print("-" * len(header))
    print(f"\nAggregate (mean over {len(beatable)} beatable instances):")
    agg = f"{'solver':20s} {'mean_cost':>9} {'mean_gap_pct':>12} {'fallbacks':>9} {'repairs':>7} {'beats_ffd':>9}"
    print(agg)
    print("-" * len(agg))
    ffd_costs = per_solver["greedy_ffd"]
    for name, cs in sorted(per_solver.items(), key=lambda kv: statistics.mean(
            (c - l) / l for c, l in zip(kv[1], lbs))):
        gap = 100 * statistics.mean((c - l) / l for c, l in zip(cs, lbs))
        fb = fb_total if name == "llm_metaheuristic" else 0
        rp = rp_total if name == "llm_metaheuristic" else 0
        beats = sum(c < f for c, f in zip(cs, ffd_costs))
        print(f"{name:20s} {statistics.mean(cs):9.3f} {gap:12.2f} {fb:9d} {rp:7d} {beats:9d}")

    print(f"\nllm vs FFD: {wins} wins, {ties} ties, {len(beatable) - wins - ties} worse "
          f"(fallbacks={fb_total} - a win only counts if fallbacks=0).")
    print(f"total wall: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
