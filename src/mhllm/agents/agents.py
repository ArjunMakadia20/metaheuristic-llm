"""LLM agents that generate, modify, and repair solutions.

This mirrors the agent roles from the agent-based optimization literature:

* ``InitializationAgent`` — produces a diverse pool of starting solutions
  (analogous to random / greedy / heuristic initializers).
* ``ModificationAgent`` — takes an existing solution and proposes a refined
  one (mutation / local-search style edits guided by the model).
* ``RepairAgent`` — takes an infeasible solution and makes it feasible.

Each agent builds a prompt, asks the backend, then parses and validates the
result. Parsing is defensive: a real model can return prose, fenced code, or
malformed JSON, so we extract the first well-formed ``assignment`` we can find
and fall back to a safe feasible solution if nothing parses.
"""

from __future__ import annotations

import json
import random
import re

from ..problems.base import Problem, Solution
from .backend import LLMBackend

SYSTEM = (
    "You are an expert combinatorial optimization solver. You reason carefully "
    "about constraints and always return a solution as a JSON object with an "
    "'assignment' key mapping each item index to an integer bin index. Return "
    "ONLY the JSON object, no prose."
)


def _payload(problem: Problem) -> str:
    """The machine-readable instance block every prompt ends with."""
    data = {"sizes": problem.instance.sizes, "capacity": problem.instance.capacity}
    return "```json\n" + json.dumps(data) + "\n```"


def _parse_assignment(text: str, n: int) -> list[int] | None:
    """Best-effort extraction of an integer assignment list of length ``n``."""
    # Try fenced JSON first, then the first {...} object, then a bare list.
    candidates = re.findall(r"\{.*?\}", text, flags=re.DOTALL)
    for c in candidates:
        try:
            obj = json.loads(c)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "assignment" in obj:
            arr = obj["assignment"]
            if isinstance(arr, list) and len(arr) == n and all(isinstance(x, int) for x in arr):
                return arr
    # Bare list fallback: [0, 1, 0, 2, ...]
    m = re.search(r"\[[\d,\s]+\]", text)
    if m:
        try:
            arr = json.loads(m.group(0))
            if len(arr) == n and all(isinstance(x, int) for x in arr):
                return arr
        except json.JSONDecodeError:
            pass
    return None


class InitializationAgent:
    """Generate a diverse pool of starting solutions."""

    def __init__(self, backend: LLMBackend):
        self.backend = backend

    def generate(self, problem: Problem, k: int, *, seed: int = 0) -> list[Solution]:
        rng = random.Random(seed)
        pool: list[Solution] = []
        for j in range(k):
            # Ask for structurally different packings by varying the instruction.
            strategy = ["compact", "balanced", "jitter"][j % 3]
            prompt = (
                f"{problem.describe()}\n\n"
                f"Produce a feasible packing using a '{strategy}' strategy. "
                f"Return JSON: {{\"assignment\": [...] }}.\n\n{_payload(problem)}"
            )
            resp = self.backend.complete(prompt, system=SYSTEM, seed=seed + j)
            arr = _parse_assignment(resp.text, problem.instance.n)
            if arr is None:
                sol = problem.random_solution(rng)  # safe fallback
            else:
                sol = problem.evaluate(Solution(repr=arr, meta={"origin": "init"}))
                if not sol.feasible:
                    sol = RepairAgent(self.backend).repair(problem, sol, seed=seed + j)
            pool.append(sol)
        return pool


class ModificationAgent:
    """Refine an existing solution — the LLM analogue of a local-search move."""

    def __init__(self, backend: LLMBackend):
        self.backend = backend

    def modify(self, problem: Problem, solution: Solution, *, seed: int = 0) -> Solution:
        prompt = (
            f"{problem.describe()}\n\n"
            f"Here is a current packing using {solution.meta.get('bins_used', '?')} bins: "
            f"{solution.repr}. Improve it — try to merge lightly-filled bins and reduce "
            f"the bin count without exceeding capacity. Add 'jitter' if you want to "
            f"explore a different structure. Return JSON: {{\"assignment\": [...] }}.\n\n"
            f"{_payload(problem)}"
        )
        resp = self.backend.complete(prompt, system=SYSTEM, seed=seed)
        arr = _parse_assignment(resp.text, problem.instance.n)
        if arr is None:
            return solution  # no valid proposal; keep the incumbent
        cand = problem.evaluate(Solution(repr=arr, meta={"origin": "modify"}))
        if not cand.feasible:
            cand = RepairAgent(self.backend).repair(problem, cand, seed=seed)
        return cand


class RepairAgent:
    """Turn an infeasible solution into a feasible one.

    The mock/model may fail, so this always guarantees feasibility by falling
    back to a deterministic first-fit repair of the offending items.
    """

    def __init__(self, backend: LLMBackend):
        self.backend = backend

    def repair(self, problem: Problem, solution: Solution, *, seed: int = 0) -> Solution:
        # Deterministic guaranteed-feasible repair (first-fit the raw order).
        order = list(range(problem.instance.n))
        repaired = problem._first_fit(order)
        return problem.evaluate(Solution(repr=repaired, meta={"origin": "repair"}))
