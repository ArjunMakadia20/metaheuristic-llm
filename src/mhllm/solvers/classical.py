"""Classical baselines: greedy first-fit-decreasing, a genetic algorithm, and
simulated annealing.

These are deliberately generic where possible. Greedy is bin-packing specific
(it uses the first-fit heuristic), while GA and SA operate on any problem that
exposes ``random_solution`` and a neighbourhood move. To keep the neighbourhood
move problem-agnostic we mutate the raw list representation directly, which
works for any list-of-ints encoding (bin packing today, assignment-style
problems tomorrow).
"""

from __future__ import annotations

import math
import random

from ..problems.base import Problem, Solution
from .base import SolveResult, Solver


def _mutate_assignment(repr: list[int], rng: random.Random, n_groups: int) -> list[int]:
    """Move one element to a different (possibly new) group."""
    child = list(repr)
    i = rng.randrange(len(child))
    # Allow opening a brand-new group so the search can escape crowded packings.
    child[i] = rng.randrange(n_groups + 1)
    # Renumber groups to be contiguous (0..k-1) so cost stays interpretable.
    return _compact(child)


def _compact(repr: list[int]) -> list[int]:
    remap: dict[int, int] = {}
    out = []
    for g in repr:
        if g not in remap:
            remap[g] = len(remap)
        out.append(remap[g])
    return out


class GreedySolver(Solver):
    """First-Fit-Decreasing: sort items largest-first, first-fit each one.

    A strong, classic heuristic for bin packing — often within a few percent of
    optimal, and the baseline any 'smart' method must beat to be interesting.
    """

    name = "greedy_ffd"

    def solve(self, problem: Problem, *, seed: int = 0) -> SolveResult:
        start = self._now()
        # FFD only makes sense for bin packing; fall back to random otherwise.
        if problem.name == "bin_packing":
            order = sorted(range(problem.instance.n), key=lambda i: -problem.instance.sizes[i])
            repr = problem._first_fit(order)
            best = problem.evaluate(Solution(repr=repr))
        else:
            best = problem.random_solution(random.Random(seed))
        return SolveResult(
            solver=self.name,
            best=best,
            wall_time_s=self._now() - start,
            history=[(0, best.cost)],
        )


class SimulatedAnnealing(Solver):
    name = "simulated_annealing"

    def __init__(self, iterations: int = 2000, t0: float = 2.0, cooling: float = 0.997):
        self.iterations = iterations
        self.t0 = t0
        self.cooling = cooling

    def solve(self, problem: Problem, *, seed: int = 0) -> SolveResult:
        rng = random.Random(seed)
        start = self._now()
        n_groups = _upper_bound_groups(problem)

        current = problem.random_solution(rng)
        best = current.copy()
        history = [(0, best.cost)]
        temp = self.t0

        for it in range(1, self.iterations + 1):
            cand_repr = _mutate_assignment(current.repr, rng, n_groups)
            cand = problem.evaluate(Solution(repr=cand_repr))
            delta = cand.cost - current.cost
            if delta <= 0 or rng.random() < math.exp(-delta / max(temp, 1e-9)):
                current = cand
                if problem.better(current.cost, best.cost) and current.feasible:
                    best = current.copy()
            temp *= self.cooling
            if it % 50 == 0:
                history.append((it, best.cost))

        history.append((self.iterations, best.cost))
        return SolveResult(
            solver=self.name,
            best=best,
            wall_time_s=self._now() - start,
            history=history,
            stats={"iterations": float(self.iterations)},
        )


class GeneticAlgorithm(Solver):
    name = "genetic_algorithm"

    def __init__(self, pop_size: int = 40, generations: int = 60, mutation_rate: float = 0.3):
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate

    def solve(self, problem: Problem, *, seed: int = 0) -> SolveResult:
        rng = random.Random(seed)
        start = self._now()
        n_groups = _upper_bound_groups(problem)

        population = [problem.random_solution(rng) for _ in range(self.pop_size)]
        best = min(population, key=lambda s: s.cost).copy()
        history = [(0, best.cost)]

        for gen in range(1, self.generations + 1):
            population.sort(key=lambda s: s.cost)
            # Elitism: keep the top half, breed the rest.
            survivors = population[: self.pop_size // 2]
            children = []
            while len(survivors) + len(children) < self.pop_size:
                p1, p2 = rng.sample(survivors, 2)
                child_repr = _crossover(p1.repr, p2.repr, rng)
                if rng.random() < self.mutation_rate:
                    child_repr = _mutate_assignment(child_repr, rng, n_groups)
                children.append(problem.evaluate(Solution(repr=_compact(child_repr))))
            population = survivors + children

            gen_best = min(population, key=lambda s: s.cost)
            if problem.better(gen_best.cost, best.cost) and gen_best.feasible:
                best = gen_best.copy()
            history.append((gen, best.cost))

        return SolveResult(
            solver=self.name,
            best=best,
            wall_time_s=self._now() - start,
            history=history,
            stats={"generations": float(self.generations)},
        )


def _crossover(a: list[int], b: list[int], rng: random.Random) -> list[int]:
    """Uniform crossover on the assignment vectors."""
    return [a[i] if rng.random() < 0.5 else b[i] for i in range(len(a))]


def _upper_bound_groups(problem: Problem) -> int:
    """Max number of groups a solution could reasonably use (one per element)."""
    if hasattr(problem, "instance") and hasattr(problem.instance, "n"):
        return problem.instance.n
    return 64
