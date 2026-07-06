"""Tests that exercise every layer offline (no API key needed)."""

import random

import pytest

from mhllm import (
    BinPacking,
    BinPackingInstance,
    GeneticAlgorithm,
    GreedySolver,
    LLMMetaheuristic,
    MockBackend,
    SimulatedAnnealing,
    random_instance,
)
from mhllm.agents import InitializationAgent, ModificationAgent, RepairAgent
from mhllm.benchmark import run_benchmark, summarize
from mhllm.problems.base import Solution


@pytest.fixture
def small_problem():
    return BinPacking(BinPackingInstance(sizes=[40, 60, 30, 70, 50, 20], capacity=100.0))


def test_lower_bound(small_problem):
    # total = 270, capacity 100 -> ceil(2.7) = 3
    assert small_problem.lower_bound() == 3.0


def test_feasibility_detection(small_problem):
    # Everything in one bin overflows.
    bad = Solution(repr=[0, 0, 0, 0, 0, 0])
    assert not small_problem.is_feasible(bad.repr)
    # First-fit of natural order is feasible.
    good = small_problem._first_fit(list(range(6)))
    assert small_problem.is_feasible(good)


def test_evaluate_sets_cost_and_feasible(small_problem):
    sol = small_problem.random_solution(random.Random(0))
    assert sol.feasible
    assert sol.cost >= small_problem.lower_bound()


def test_greedy_beats_or_matches_lower_bound(small_problem):
    res = GreedySolver().solve(small_problem, seed=0)
    assert res.feasible
    assert res.cost >= small_problem.lower_bound()


@pytest.mark.parametrize("solver_cls", [SimulatedAnnealing, GeneticAlgorithm])
def test_metaheuristics_return_feasible(solver_cls, small_problem):
    res = solver_cls().solve(small_problem, seed=1)
    assert res.feasible
    assert res.best.cost < float("inf")


def test_llm_solver_offline(small_problem):
    res = LLMMetaheuristic(backend=MockBackend()).solve(small_problem, seed=0)
    assert res.feasible
    assert res.stats["llm_calls"] > 0


def test_initialization_agent_pool_is_feasible(small_problem):
    pool = InitializationAgent(MockBackend()).generate(small_problem, k=4, seed=0)
    assert len(pool) == 4
    assert all(s.feasible for s in pool)


def test_repair_agent_fixes_infeasible(small_problem):
    broken = small_problem.evaluate(Solution(repr=[0, 0, 0, 0, 0, 0]))
    assert not broken.feasible
    fixed = RepairAgent(MockBackend()).repair(small_problem, broken, seed=0)
    assert fixed.feasible


def test_modification_agent_returns_feasible(small_problem):
    start = small_problem.random_solution(random.Random(2))
    out = ModificationAgent(MockBackend()).modify(small_problem, start, seed=0)
    assert out.feasible


def test_oversized_item_rejected():
    with pytest.raises(ValueError):
        BinPacking(BinPackingInstance(sizes=[150], capacity=100.0))


def test_benchmark_runs_and_summarizes():
    instances = {"tiny": random_instance(10, seed=1)}
    solvers = [GreedySolver(), LLMMetaheuristic(backend=MockBackend())]
    records = run_benchmark(solvers, instances, seeds=[0, 1])
    assert len(records) == 4
    rows = summarize(records)
    assert all("mean_gap_pct" in r for r in rows)
    assert all(r["feasible_rate"] == 1.0 for r in rows)
