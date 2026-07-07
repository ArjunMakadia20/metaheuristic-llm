"""Benchmark harness.

Runs a set of solvers across a set of instances and multiple seeds, then
reports the metrics that actually matter for a paper: mean cost, optimality
gap vs. a lower bound, feasibility rate, and wall-clock time. Results are
returned as plain dicts so you can dump them to CSV/JSON or feed a plot.

Rigorous benchmarking (multiple seeds, gap to a bound, honest timing) is what
separates a workshop-worthy result from a demo — so this is intentionally the
most careful module in the library.
"""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass

from ..problems.base import Problem
from ..solvers.base import Solver


@dataclass
class RunRecord:
    solver: str
    instance: str
    seed: int
    cost: float
    feasible: bool
    lower_bound: float
    gap: float  # (cost - lb) / lb, in fractional terms
    wall_time_s: float
    llm_calls: float
    fallbacks: float = 0.0  # LLM calls that produced nothing parseable
    repairs: float = 0.0  # infeasible model outputs that needed repair


def run_benchmark(
    solvers: list[Solver],
    instances: dict[str, Problem],
    *,
    seeds: list[int] | None = None,
) -> list[RunRecord]:
    seeds = seeds or [0, 1, 2]
    records: list[RunRecord] = []
    for inst_name, problem in instances.items():
        lb = problem.lower_bound()
        for solver in solvers:
            for seed in seeds:
                result = solver.solve(problem, seed=seed)
                gap = (result.cost - lb) / lb if lb > 0 else 0.0
                records.append(
                    RunRecord(
                        solver=solver.name,
                        instance=inst_name,
                        seed=seed,
                        cost=result.cost,
                        feasible=result.feasible,
                        lower_bound=lb,
                        gap=gap,
                        wall_time_s=result.wall_time_s,
                        llm_calls=result.stats.get("llm_calls", 0.0),
                        fallbacks=result.stats.get("fallbacks", 0.0),
                        repairs=result.stats.get("repairs", 0.0),
                    )
                )
    return records


def summarize(records: list[RunRecord]) -> list[dict]:
    """Aggregate per-solver: mean cost, mean gap, feasibility rate, mean time."""
    by_solver: dict[str, list[RunRecord]] = {}
    for r in records:
        by_solver.setdefault(r.solver, []).append(r)

    rows = []
    for solver, rs in by_solver.items():
        rows.append(
            {
                "solver": solver,
                "mean_cost": round(statistics.mean(r.cost for r in rs), 3),
                "mean_gap_pct": round(100 * statistics.mean(r.gap for r in rs), 2),
                "feasible_rate": round(sum(r.feasible for r in rs) / len(rs), 3),
                "mean_time_s": round(statistics.mean(r.wall_time_s for r in rs), 4),
                # Total LLM calls that silently fell back to a heuristic. For a
                # trustworthy --ollama run of the LLM solver this should be 0.
                "fallbacks": int(sum(r.fallbacks for r in rs)),
                "repairs": int(sum(r.repairs for r in rs)),
                "runs": len(rs),
            }
        )
    rows.sort(key=lambda x: x["mean_gap_pct"])
    return rows


def format_table(rows: list[dict]) -> str:
    """Render a summary as a fixed-width text table (no dependencies)."""
    if not rows:
        return "(no results)"
    cols = ["solver", "mean_cost", "mean_gap_pct", "feasible_rate", "mean_time_s", "fallbacks", "repairs", "runs"]
    widths = {c: max(len(c), max(len(str(row[c])) for row in rows)) for c in cols}
    header = "  ".join(c.ljust(widths[c]) for c in cols)
    sep = "  ".join("-" * widths[c] for c in cols)
    lines = [header, sep]
    for row in rows:
        lines.append("  ".join(str(row[c]).ljust(widths[c]) for c in cols))
    return "\n".join(lines)


def records_to_dicts(records: list[RunRecord]) -> list[dict]:
    return [asdict(r) for r in records]
