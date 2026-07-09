"""The LLM-guided metaheuristic: an evolutionary loop where the mutation and
repair operators are LLM agents instead of hand-coded rules.

Loop:
  1. InitializationAgent seeds a diverse population.
  2. Each generation, ModificationAgent refines the best incumbents.
  3. RepairAgent guarantees feasibility.
  4. Keep the best; track convergence and LLM-call budget.

This is the piece that mirrors your research directly, and it's what you'll
benchmark against the classical baselines. The backend is injected, so the
exact same solver runs offline (MockBackend) or against a real local model
(OllamaBackend).

The modify operator has two modes (see ``ModificationAgent``): ``move`` (default)
where the model picks one validated-in-code move, and ``assignment`` where it
re-emits the whole vector. Move mode uses plateau acceptance (a non-worsening
move is accepted) because a single move rarely *strictly* reduces the bin count
in one step — that is the correct semantics for a local-search move operator and
lets the search traverse equal-cost states toward an improvement.
"""

from __future__ import annotations

from ..agents.agents import InitializationAgent, ModificationAgent
from ..agents.backend import LLMBackend, MockBackend
from ..problems.base import Problem, Solution
from .base import SolveResult, Solver


def _warm_start(problem: Problem) -> Solution | None:
    """A deterministic first-fit-decreasing packing to seed the population.

    Warm-starting a metaheuristic with a construction heuristic is standard
    practice: it hands the LLM modify-operator a strong incumbent to improve and
    guarantees the solver never finishes worse than greedy. Any result *below*
    greedy is then attributable to the model's consolidation, not the seed.
    Returns None for problems that don't expose a first-fit constructor.
    """
    if hasattr(problem, "_first_fit") and hasattr(problem, "instance"):
        order = sorted(range(problem.instance.n), key=lambda i: -problem.instance.sizes[i])
        return problem.evaluate(Solution(repr=problem._first_fit(order), meta={"origin": "seed_ffd"}))
    return None


def _concentration(problem: Problem, repr_: list[int]) -> float:
    """Sum of squared bin loads — the fill-concentration potential.

    For a fixed total load, this is maximised by pushing load into fewer, fuller
    bins (and correspondingly emptying others), which is exactly the direction
    that makes a subsequent 'empty' or 'merge' possible. Used only to break ties
    among equal-cost sideways moves, never to change the LLM's chosen move.
    """
    sizes = problem.instance.sizes
    loads: dict[int, float] = {}
    for i, b in enumerate(repr_):
        loads[b] = loads.get(b, 0.0) + sizes[i]
    return sum(v * v for v in loads.values())


class LLMMetaheuristic(Solver):
    name = "llm_metaheuristic"

    def __init__(
        self,
        backend: LLMBackend | None = None,
        pop_size: int = 6,
        generations: int = 8,
        modify_mode: str = "move",
        sideways: str = "concentrate",
        samples_per_move: int = 1,
    ):
        if sideways not in ("plateau", "concentrate"):
            raise ValueError(f"sideways must be 'plateau' or 'concentrate', got {sideways!r}")
        if samples_per_move < 1:
            raise ValueError(f"samples_per_move must be >= 1, got {samples_per_move}")
        self.backend = backend or MockBackend()
        self.pop_size = pop_size
        self.generations = generations
        self.modify_mode = modify_mode
        # Best-of-N sampling: draw this many candidate moves from the model per
        # step and keep the best one it produced (lowest cost, then highest fill
        # concentration). The model still generates every candidate — this only
        # picks among the model's own proposals — so the trust metrics stay honest
        # while filtering out its frequent unproductive/illegal moves.
        self.samples_per_move = samples_per_move
        # How equal-cost (sideways) moves are accepted in move mode:
        #   "plateau"     — accept any non-worsening feasible move (pure plateau walk).
        #   "concentrate" — accept a sideways move only if it raises the packing's
        #                    fill concentration (sum of load^2). Fixed total load
        #                    means higher concentration skews load toward full bins
        #                    and leaves emptier ones, which is what lets a later
        #                    'empty'/'merge' drop the count. This guides the LLM's
        #                    noisy swaps toward productive states without the code
        #                    choosing the move — the model still proposes every one.
        self.sideways = sideways

    def solve(self, problem: Problem, *, seed: int = 0) -> SolveResult:
        start = self._now()
        init = InitializationAgent(self.backend)
        modifier = ModificationAgent(self.backend, mode=self.modify_mode)
        llm_calls = 0

        # Trust counters: how many LLM calls silently fell back to a heuristic
        # (parse failure) or needed feasibility repair. A run where these are 0
        # genuinely used the model for every accepted solution.
        fallbacks = 0
        repairs = 0
        # Move-mode diagnostics: did the model pick legal, applicable moves?
        moves_applied = 0
        moves_rejected = 0

        population = init.generate(problem, self.pop_size, seed=seed)
        llm_calls += self.pop_size
        fallbacks += sum(1 for s in population if s.meta.get("fallback"))
        repairs += sum(1 for s in population if s.meta.get("repaired"))
        # Warm start: seed the pool with a deterministic FFD packing so the modify
        # operator refines a strong incumbent (not init noise) and the solver
        # never finishes worse than greedy.
        seed_sol = _warm_start(problem)
        if seed_sol is not None:
            population.append(seed_sol)
        best = min(population, key=lambda s: s.cost).copy()
        history = [(0, best.cost)]

        for gen in range(1, self.generations + 1):
            population.sort(key=lambda s: s.cost)
            # Refine the top third; carry the rest forward for diversity.
            n_refine = max(1, self.pop_size // 3)
            refined = []
            for parent in population[:n_refine]:
                base = seed + gen * 100 + len(refined) * 10
                child = self._best_of_n(modifier, problem, parent, base)
                llm_calls += self.samples_per_move
                if child.meta.get("fallback"):
                    fallbacks += 1
                if child.meta.get("repaired"):
                    repairs += 1
                if child.meta.get("move_status") == "applied":
                    moves_applied += 1
                elif child.meta.get("move_status") == "rejected":
                    moves_rejected += 1
                # Acceptance. In move mode a single move rarely *strictly* reduces
                # the bin count, so we must accept sideways (equal-cost) moves or
                # the operator is inert. A strict improvement is always taken; an
                # equal-cost move is taken per the `sideways` rule (plain plateau,
                # or only if it raises fill concentration). In assignment mode keep
                # strict elitism. Either way the global best (below) only advances
                # on a real improvement, so the greedy floor still holds.
                if self.modify_mode != "move":
                    accept = child.feasible and problem.better(child.cost, parent.cost)
                elif not child.feasible:
                    accept = False
                elif problem.better(child.cost, parent.cost):
                    accept = True  # strict improvement (fewer bins)
                elif problem.better(parent.cost, child.cost):
                    accept = False  # regression
                elif self.sideways == "concentrate":
                    accept = _concentration(problem, child.repr) > _concentration(problem, parent.repr)
                else:  # "plateau"
                    accept = True
                refined.append(child if accept else parent.copy())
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
                "moves_applied": float(moves_applied),
                "moves_rejected": float(moves_rejected),
            },
        )

    def _best_of_n(self, modifier, problem: Problem, parent: Solution, base_seed: int) -> Solution:
        """Draw ``samples_per_move`` candidate moves and return the best one.

        Ranking: feasible first, then fewer bins, then higher fill concentration
        (which favours a move that opens room for a later consolidation over an
        inert one). With ``samples_per_move == 1`` this is exactly a single
        ``modifier.modify`` call, so default behaviour is unchanged.
        """
        best = None
        best_key = None
        for s in range(self.samples_per_move):
            cand = modifier.modify(problem, parent, seed=base_seed + s)
            key = (
                0 if cand.feasible else 1,
                cand.cost,
                -_concentration(problem, cand.repr),
            )
            if best_key is None or key < best_key:
                best, best_key = cand, key
        return best
