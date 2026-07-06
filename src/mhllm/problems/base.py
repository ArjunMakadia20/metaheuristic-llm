"""Abstract base classes for combinatorial optimization problems.

A ``Problem`` owns an instance's data, knows how to evaluate the cost of a
candidate ``Solution``, and can check feasibility. Everything else in the
library (solvers, agents, benchmarks) is written against these interfaces, so
adding a new problem (TSP, VRP, job-shop) only requires subclassing here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

# A solution's concrete representation is problem-specific (a list of bin
# indices, a permutation of cities, etc.), so we keep it generic.
SolutionRepr = TypeVar("SolutionRepr")


@dataclass
class Solution(Generic[SolutionRepr]):
    """A candidate solution plus cached metadata.

    ``repr`` is the raw representation the problem understands. ``cost`` and
    ``feasible`` are filled in by ``Problem.evaluate`` so downstream code never
    recomputes them by accident.
    """

    repr: SolutionRepr
    cost: float = float("inf")
    feasible: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def copy(self) -> "Solution[SolutionRepr]":
        import copy as _copy

        return Solution(
            repr=_copy.deepcopy(self.repr),
            cost=self.cost,
            feasible=self.feasible,
            meta=dict(self.meta),
        )


class Problem(ABC, Generic[SolutionRepr]):
    """Base class for a single problem instance.

    Subclasses must define how to score a solution, whether it is feasible,
    and how to describe the instance to an LLM in plain text.
    """

    #: Human-readable problem family name, e.g. "bin_packing".
    name: str = "abstract"

    #: True when smaller cost is better (minimization). Most classic
    #: combinatorial problems minimize; flip this for maximization.
    minimize: bool = True

    @abstractmethod
    def evaluate(self, solution: Solution[SolutionRepr]) -> Solution[SolutionRepr]:
        """Populate ``solution.cost`` and ``solution.feasible`` in place and return it."""

    @abstractmethod
    def is_feasible(self, repr: SolutionRepr) -> bool:
        """Return whether a raw representation satisfies all hard constraints."""

    @abstractmethod
    def random_solution(self, rng) -> Solution[SolutionRepr]:
        """Return a random (not necessarily good) feasible solution."""

    @abstractmethod
    def describe(self) -> str:
        """Return a plain-text description of the instance for an LLM prompt."""

    @abstractmethod
    def lower_bound(self) -> float:
        """Return a valid lower bound on the optimal cost (for computing gaps).

        If no tight bound is known, return a trivial but valid one.
        """

    def better(self, a: float, b: float) -> bool:
        """Return True if cost ``a`` is strictly better than cost ``b``."""
        return a < b if self.minimize else a > b
