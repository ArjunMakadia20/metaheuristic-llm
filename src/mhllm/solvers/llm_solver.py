"""The LLM-guided metaheuristic: an evolutionary loop where the mutation and
repair operators are LLM agents instead of hand-coded rules.

Loop:
  1. InitializationAgent seeds a diverse population.
  2. Each generation, ModificationAgent refines the best incumbents.
  3. RepairAgent guarantees feasibility.
  4. Keep the best; track convergence and LLM-call budget.

This is the piece that mirrors your research directly, and it's what you'll
benchmark against the classical baselines. The backend is injected, so the
exact same solver runs offline (MockBackend) or against a real model
(AnthropicBackend).
"""

from __future__ import annotations

from ..agents.agents import InitializationAgent, ModificationAgent
from ..agents.backend import LLMBackend, MockBackend
from ..problems.base import Problem
from .base import SolveResult, Solver


class LLMMetaheuristic(Solver):
    name = "llm_metaheuristic"

    def __init__(
        self,
        backend: LLMBackend | None = None,
        pop_size: int = 6,
        generations: int = 8,
    ):
        self.backend = backend or MockBackend()
        self.pop_size = pop_size
        self.generations = generations

    def solve(self, problem: Problem, *, seed: int = 0) -> SolveResult:
        start = self._now()
        init = InitializationAgent(self.backend)
        modifier = ModificationAgent(self.backend)
        llm_calls = 0

        # Trust counters: how many LLM calls silently fell back to a heuristic
        # (parse failure) or needed feasibility repair. A run where these are 0
        # genuinely used the model for every accepted solution.
        fallbacks = 0
        repairs = 0

        population = init.generate(problem, self.pop_size, seed=seed)
        llm_calls += self.pop_size
        fallbacks += sum(1 for s in population if s.meta.get("fallback"))
        repairs += sum(1 for s in population if s.meta.get("repaired"))
        best = min(population, key=lambda s: s.cost).copy()
        history = [(0, best.cost)]

        for gen in range(1, self.generations + 1):
            population.sort(key=lambda s: s.cost)
            # Refine the top third; carry the rest forward for diversity.
            n_refine = max(1, self.pop_size // 3)
            refined = []
            for parent in population[:n_refine]:
                child = modifier.modify(problem, parent, seed=seed + gen * 100 + len(refined))
                llm_calls += 1
                if child.meta.get("fallback"):
                    fallbacks += 1
                if child.meta.get("repaired"):
                    repairs += 1
                refined.append(child)
            population = refined + population[n_refine:]

            gen_best = min(population, key=lambda s: s.cost)
            if problem.better(gen_best.cost, best.cost) and gen_best.feasible:
                best = gen_best.copy()
            history.append((gen, best.cost))

        return SolveResult(
            solver=self.name,
            best=best,
            wall_time_s=self._now() - start,
            history=history,
            stats={
                "llm_calls": float(llm_calls),
                "generations": float(self.generations),
                "fallbacks": float(fallbacks),
                "repairs": float(repairs),
            },
        )
