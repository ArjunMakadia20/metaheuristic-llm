"""1-D bin packing.

Given ``n`` items with sizes and identical bins of ``capacity``, pack every
item into a bin without exceeding capacity, using as few bins as possible.

Representation: a list ``assignment`` of length ``n`` where ``assignment[i]``
is the (integer) bin index that item ``i`` is placed in. The number of
distinct bins used is the cost.

Bin packing is a good first problem because feasibility and cost are trivial
to verify by hand, and a solid lower bound (ceil(sum(sizes) / capacity)) makes
optimality gaps meaningful.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .base import Problem, Solution


@dataclass
class BinPackingInstance:
    sizes: list[float]
    capacity: float

    @property
    def n(self) -> int:
        return len(self.sizes)


class BinPacking(Problem[list[int]]):
    name = "bin_packing"
    minimize = True

    def __init__(self, instance: BinPackingInstance):
        if any(s > instance.capacity for s in instance.sizes):
            raise ValueError("An item is larger than the bin capacity; infeasible instance.")
        self.instance = instance

    # --- core interface -------------------------------------------------
    def evaluate(self, solution: Solution[list[int]]) -> Solution[list[int]]:
        repr = solution.repr
        feasible = self.is_feasible(repr)
        solution.feasible = feasible
        if feasible:
            solution.cost = float(len(set(repr)))
        else:
            # Penalize infeasible solutions so search still gets gradient signal:
            # base cost = n bins (worst case) + overflow amount.
            overflow = self._total_overflow(repr)
            solution.cost = float(self.instance.n) + overflow
        solution.meta["bins_used"] = len(set(repr))
        return solution

    def is_feasible(self, repr: list[int]) -> bool:
        if len(repr) != self.instance.n:
            return False
        return self._total_overflow(repr) == 0.0

    def _total_overflow(self, repr: list[int]) -> float:
        loads: dict[int, float] = {}
        for item, bin_idx in enumerate(repr):
            loads[bin_idx] = loads.get(bin_idx, 0.0) + self.instance.sizes[item]
        return sum(max(0.0, load - self.instance.capacity) for load in loads.values())

    def random_solution(self, rng) -> Solution[list[int]]:
        # First-fit on a random item order always yields a feasible packing.
        order = list(range(self.instance.n))
        rng.shuffle(order)
        repr = self._first_fit(order)
        return self.evaluate(Solution(repr=repr))

    def _first_fit(self, order: list[int]) -> list[int]:
        bins: list[float] = []
        assignment = [0] * self.instance.n
        for item in order:
            size = self.instance.sizes[item]
            placed = False
            for b, load in enumerate(bins):
                if load + size <= self.instance.capacity + 1e-9:
                    bins[b] += size
                    assignment[item] = b
                    placed = True
                    break
            if not placed:
                bins.append(size)
                assignment[item] = len(bins) - 1
        return assignment

    def describe(self) -> str:
        sizes = ", ".join(f"item {i}: {s:g}" for i, s in enumerate(self.instance.sizes))
        return (
            f"Bin packing instance with {self.instance.n} items and bin capacity "
            f"{self.instance.capacity:g}. Item sizes are [{sizes}]. Assign every item "
            f"to a bin so that the total size in each bin does not exceed capacity, "
            f"minimizing the number of bins used."
        )

    def lower_bound(self) -> float:
        return float(math.ceil(sum(self.instance.sizes) / self.instance.capacity))


# --- instance generation ------------------------------------------------
def random_instance(n: int, capacity: float = 100.0, *, seed: int | None = None) -> BinPacking:
    import random

    rng = random.Random(seed)
    sizes = [float(rng.randint(1, int(capacity * 0.6))) for _ in range(n)]
    return BinPacking(BinPackingInstance(sizes=sizes, capacity=capacity))
