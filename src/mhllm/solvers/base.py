"""Solver interface and the result object returned by every solver."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..problems.base import Problem, Solution


@dataclass
class SolveResult:
    """Everything the benchmark harness needs from a single solve run."""

    solver: str
    best: Solution
    wall_time_s: float
    #: (iteration, best_cost_so_far) samples for convergence plots.
    history: list[tuple[int, float]] = field(default_factory=list)
    #: Optional counters, e.g. {"llm_calls": 12, "iterations": 500}.
    stats: dict[str, float] = field(default_factory=dict)

    @property
    def cost(self) -> float:
        return self.best.cost

    @property
    def feasible(self) -> bool:
        return self.best.feasible


class Solver(ABC):
    """Base class for all solvers (classical and LLM-driven)."""

    name: str = "abstract-solver"

    @abstractmethod
    def solve(self, problem: Problem, *, seed: int = 0) -> SolveResult:
        """Solve ``problem`` and return a :class:`SolveResult`."""

    # Small helper so subclasses can time themselves consistently.
    @staticmethod
    def _now() -> float:
        return time.perf_counter()
