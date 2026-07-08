"""Tests that exercise every layer offline (no API key needed)."""

import json
import random

import pytest

from mhllm import (
    AnthropicBackend,
    BinPacking,
    BinPackingInstance,
    GeneticAlgorithm,
    GreedySolver,
    LLMMetaheuristic,
    MockBackend,
    OllamaBackend,
    SimulatedAnnealing,
    random_instance,
)
from mhllm.agents import InitializationAgent, ModificationAgent, RepairAgent
from mhllm.agents.agents import _apply_move, _parse_assignment, _parse_move
from mhllm.agents.backend import LLMBackend, LLMResponse
from mhllm.benchmark import run_benchmark, summarize
from mhllm.problems.base import Solution


class _StubBackend(LLMBackend):
    """Returns a fixed text regardless of prompt — for exercising parse paths."""

    name = "stub"

    def __init__(self, text: str):
        self._text = text

    def complete(self, prompt: str, *, system: str = "", seed: int = 0) -> LLMResponse:
        return LLMResponse(text=self._text)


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
    # A trustworthy mock run never falls back or repairs.
    assert all(r["fallbacks"] == 0 for r in rows)


# --- zero-cost guarantee -------------------------------------------------
def test_anthropic_backend_is_disabled():
    with pytest.raises(RuntimeError, match="zero-cost"):
        AnthropicBackend()


# --- parsing robustness --------------------------------------------------
@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"assignment": [0,1,2,0,1,2]}', [0, 1, 2, 0, 1, 2]),
        ("sure!\n```json\n{\"assignment\": [0,0,1,1,2,2]}\n```\nhope that helps", [0, 0, 1, 1, 2, 2]),
        ('{"assignment": [0.0, 1.0, 2.0, 0.0, 1.0, 2.0]}', [0, 1, 2, 0, 1, 2]),  # integral floats
        ('{"assignment": ["0","1","2","0","1","2"]}', [0, 1, 2, 0, 1, 2]),  # quoted digits
        ("the answer is [0, 1, 2, 0, 1, 2] ok", [0, 1, 2, 0, 1, 2]),  # bare list
        ('{"reasoning": "x", "assignment": [1,1,0,0,2,2]}', [1, 1, 0, 0, 2, 2]),  # extra keys
    ],
)
def test_parse_assignment_extracts_valid(text, expected):
    assert _parse_assignment(text, 6) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "I cannot help with that.",
        "{}",
        '{"assignment": [0, 1]}',  # wrong length
        '{"assignment": [true, false, true, false, true, false]}',  # bools are not bins
        "the item sizes are [40, 60, 30, 70, 50, 20]",  # echoed sizes (values >= n) rejected
    ],
)
def test_parse_assignment_rejects_bad(text):
    assert _parse_assignment(text, 6) is None


# --- visible-failure path (no silent degradation) ------------------------
def test_modification_agent_flags_and_warns_on_unparseable(small_problem, caplog):
    start = small_problem.random_solution(random.Random(0))
    stub = _StubBackend("sorry, I can't produce that")
    with caplog.at_level("WARNING", logger="mhllm.agents"):
        out = ModificationAgent(stub).modify(small_problem, start, seed=0)
    assert out.meta.get("fallback") == "modify_parse"  # tagged, not silent
    assert "no parseable assignment" in caplog.text


def test_llm_solver_counts_fallbacks(small_problem):
    stub = _StubBackend("garbage with no assignment anywhere")
    res = LLMMetaheuristic(backend=stub, pop_size=3, generations=2).solve(small_problem, seed=0)
    assert res.stats["fallbacks"] > 0  # every call failed to parse -> visible in stats
    assert res.feasible  # random fallback is still a feasible packing


# --- Ollama backend: zero-cost, thinking disabled, visible on empty ------
class _FakeResp:
    def __init__(self, data: bytes):
        self._data = data

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_ollama_uses_chat_endpoint_with_thinking_off(monkeypatch):
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode())
        return _FakeResp(
            json.dumps(
                {"message": {"content": '{"assignment": [0,1,2,0,1,2]}'}, "done_reason": "stop", "eval_count": 20}
            ).encode()
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    resp = OllamaBackend().complete("prompt", system="sys", seed=1)

    assert captured["url"].endswith("/api/chat")          # not /api/generate
    assert captured["body"]["think"] is False             # top-level thinking switch
    assert captured["body"]["options"]["num_predict"] == 1024  # runaway cap
    assert resp.text == '{"assignment": [0,1,2,0,1,2]}'
    assert resp.meta["empty"] is False


def test_ollama_warns_visibly_on_empty_response(monkeypatch, caplog):
    def fake_urlopen(req, timeout=None):
        return _FakeResp(json.dumps({"message": {"content": "   "}, "done_reason": "stop"}).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with caplog.at_level("WARNING", logger="mhllm.backend"):
        resp = OllamaBackend().complete("prompt")
    assert resp.meta["empty"] is True
    assert "EMPTY" in caplog.text


# --- feasibility-preserving repair --------------------------------------
def test_repair_preserves_already_feasible_bins():
    # bin {0,1}=90 is fine; bin {2,3}=120 overflows. Repair must fix only the
    # overflow and leave the feasible bin's membership intact.
    prob = BinPacking(BinPackingInstance(sizes=[60, 30, 70, 50], capacity=100.0))
    broken = prob.evaluate(Solution(repr=[0, 0, 1, 1]))
    assert not broken.feasible
    fixed = RepairAgent(MockBackend()).repair(prob, broken, seed=0)
    assert fixed.feasible
    assert fixed.repr[0] == fixed.repr[1]  # items 0 and 1 stayed together
    assert fixed.repr[2] != fixed.repr[3]  # the overflow pair was split


def test_repair_consolidates_a_near_miss_to_optimal():
    # A one-bin-overflow near-miss should repair to the optimal 2 bins, not blow
    # up into many bins.
    prob = BinPacking(BinPackingInstance(sizes=[50, 50, 50, 50], capacity=100.0))
    broken = prob.evaluate(Solution(repr=[0, 0, 0, 1]))  # bin 0 holds 150
    fixed = RepairAgent(MockBackend()).repair(prob, broken, seed=0)
    assert fixed.feasible
    assert fixed.cost == 2.0


# --- warm-start floor: never worse than greedy --------------------------
def test_llm_solver_never_worse_than_greedy_even_with_useless_backend():
    prob = random_instance(18, capacity=100.0, seed=201)  # greedy leaves a gap
    greedy = GreedySolver().solve(prob, seed=0)
    stub = _StubBackend("no assignment here, just prose")  # every LLM call fails
    llm = LLMMetaheuristic(backend=stub, pop_size=4, generations=3, modify_mode="assignment").solve(
        prob, seed=0
    )
    assert llm.feasible
    assert llm.cost <= greedy.cost  # FFD warm start guarantees the floor
    assert llm.stats["fallbacks"] > 0  # and we can see the backend was useless


# --- move-based modify operator -----------------------------------------
@pytest.fixture
def four_bins():
    # Each item in its own bin: loads 40, 60, 30, 70. Several pairs can merge.
    prob = BinPacking(BinPackingInstance(sizes=[40, 60, 30, 70], capacity=100.0))
    return prob, prob.evaluate(Solution(repr=[0, 1, 2, 3]))


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"merge": [0, 1]}', ("merge", (0, 1))),
        ("let's combine them:\n```json\n{\"merge\": [2, 3]}\n```", ("merge", (2, 3))),
        ('{"reason": "x", "merge": [1, 0]}', ("merge", (1, 0))),
        ('{"move": {"item": 3, "to": 1}}', ("move", (3, 1))),
        ('{"move": {"item": "2", "to": "0"}}', ("move", (2, 0))),  # quoted digits coerced
        ('{"empty": 2}', ("empty", (2,))),  # redistribute a whole bin
        ('{"reason": "lightest", "empty": "0"}', ("empty", (0,))),  # quoted digit coerced
        ('{"swap": [1, 4]}', ("swap", (1, 4))),  # exchange two items
    ],
)
def test_parse_move_extracts_valid(text, expected):
    assert _parse_move(text) == expected


@pytest.mark.parametrize(
    "text",
    ["", "   ", "no json here", "{}", '{"merge": [1]}', '{"merge": [1,2,3]}',
     '{"swap": [1]}', '{"empty": [1, 2]}'],  # empty takes a scalar, swap a pair
)
def test_parse_move_rejects_bad(text):
    assert _parse_move(text) is None


def test_apply_merge_valid_reduces_bins(four_bins):
    prob, sol = four_bins
    new, status = _apply_move(prob, sol, ("merge", (0, 1)))  # 40 + 60 = 100
    assert status == "applied"
    assert new.feasible
    assert new.cost == 3.0  # 4 bins -> 3
    assert new.repr[1] == new.repr[0]  # item 1 moved into bin 0


@pytest.mark.parametrize(
    "move,reason",
    [
        (("merge", (0, 0)), "same_bin"),
        (("merge", (1, 3)), "exceeds_capacity"),  # 60 + 70 = 130 > 100
        (("merge", (0, 9)), "unknown_bin"),
        (("move", (3, 1)), "exceeds_capacity"),  # bin 1 has 60, +70 > 100
        (("move", (99, 0)), "bad_item"),
        (("move", (0, 0)), "no_op"),  # item 0 already in bin 0
    ],
)
def test_apply_move_rejects_illegal(four_bins, move, reason):
    prob, sol = four_bins
    new, status = _apply_move(prob, sol, move)
    assert new is None
    assert status == reason


def test_apply_item_move_valid(four_bins):
    prob, sol = four_bins
    new, status = _apply_move(prob, sol, ("move", (2, 0)))  # item 2 (30) into bin 0 (40) -> 70
    assert status == "applied"
    assert new.feasible
    assert new.repr[2] == 0


def test_apply_swap_valid_is_cost_neutral(four_bins):
    prob, sol = four_bins  # singletons 40,60,30,70 in bins 0,1,2,3
    new, status = _apply_move(prob, sol, ("swap", (0, 2)))  # exchange 40 and 30
    assert status == "applied"
    assert new.feasible
    assert new.cost == sol.cost  # swap never changes the bin count
    assert new.repr[0] == 2 and new.repr[2] == 0  # items exchanged bins


def test_apply_swap_rejects_overflow():
    # bin 0 = {70,10}=80, bin 1 = {50,50}=100. Swapping the 70 for a 50 overflows bin 1.
    prob = BinPacking(BinPackingInstance(sizes=[70, 10, 50, 50], capacity=100.0))
    sol = prob.evaluate(Solution(repr=[0, 0, 1, 1]))
    new, status = _apply_move(prob, sol, ("swap", (0, 2)))  # bin1: 100-50+70=120 > 100
    assert new is None
    assert status == "exceeds_capacity"


def test_apply_empty_redistributes_and_drops_a_bin():
    # Three bins of load 60, no pair merges (60+60>100), but bin 2's items (35,25)
    # scatter into the gaps of bins 0 and 1 — the move a single merge can't make.
    prob = BinPacking(BinPackingInstance(sizes=[60, 60, 35, 25], capacity=100.0))
    sol = prob.evaluate(Solution(repr=[0, 1, 2, 2]))
    assert sol.cost == 3.0
    # No wholesale merge is possible here.
    for pair in [(0, 1), (0, 2), (1, 2)]:
        _, why = _apply_move(prob, sol, ("merge", pair))
        assert why == "exceeds_capacity"
    new, status = _apply_move(prob, sol, ("empty", (2,)))
    assert status == "applied"
    assert new.feasible
    assert new.cost == 2.0  # bin 2 emptied by redistribution
    assert 2 not in set(new.repr)


def test_apply_empty_rejects_when_items_do_not_fit(four_bins):
    prob, sol = four_bins  # singletons; emptying bin 3 (70) needs 70 of free room somewhere
    # bins 0,1,2 hold 40,60,30 -> free 60,40,70. 70 fits into bin 2 (free 70), so
    # emptying bin 3 actually succeeds. Emptying bin 1 (60) also fits. Use a tight case:
    prob2 = BinPacking(BinPackingInstance(sizes=[80, 80, 30, 30], capacity=100.0))
    sol2 = prob2.evaluate(Solution(repr=[0, 1, 2, 2]))  # bin2 = {30,30}=60
    # Emptying bin 0 (item 80) needs 80 of contiguous free room; bins 1,2 have free 20,40. Fails.
    new, status = _apply_move(prob2, sol2, ("empty", (0,)))
    assert new is None
    assert status == "no_room"


def test_modification_move_mode_applies_merge(four_bins):
    prob, sol = four_bins
    agent = ModificationAgent(_StubBackend('{"merge": [2, 3]}'), mode="move")  # 30 + 70 = 100
    out = agent.modify(prob, sol, seed=0)
    assert out.feasible
    assert out.cost == 3.0
    assert out.meta.get("move_status") == "applied"
    assert out.meta.get("fallback") is None


def test_modification_move_mode_rejects_bad_move_without_fallback(four_bins, caplog):
    prob, sol = four_bins
    agent = ModificationAgent(_StubBackend('{"merge": [1, 3]}'), mode="move")  # 130 > 100
    out = agent.modify(prob, sol, seed=0)
    assert out.cost == sol.cost  # incumbent kept
    assert out.meta.get("move_status") == "rejected"
    assert out.meta.get("move_reject_reason") == "exceeds_capacity"
    assert out.meta.get("fallback") is None  # a rejected move is NOT a parse fallback


def test_modification_move_mode_malformed_is_visible_fallback(four_bins, caplog):
    prob, sol = four_bins
    agent = ModificationAgent(_StubBackend("I cannot help with that"), mode="move")
    with caplog.at_level("WARNING", logger="mhllm.agents"):
        out = agent.modify(prob, sol, seed=0)
    assert out.meta.get("fallback") == "modify_parse"  # tagged, not silent
    assert "no parseable" in caplog.text


def test_move_operator_consolidates_suboptimal_offline(four_bins):
    # The move-aware MockBackend should pick a valid merge and consolidate.
    prob, sol = four_bins  # 4 bins, optimum is 2 (40+60, 30+70)
    agent = ModificationAgent(MockBackend(), mode="move")
    out = agent.modify(prob, sol, seed=0)
    assert out.feasible
    assert out.cost < sol.cost  # genuinely fewer bins


def test_apply_empty_rejects_unknown_bin(four_bins):
    prob, sol = four_bins
    new, status = _apply_move(prob, sol, ("empty", (99,)))
    assert new is None
    assert status == "unknown_bin"


def test_move_operator_empties_bin_offline_when_no_merge():
    # No two bins merge (all load 60), but bin 2's items scatter into the gaps.
    # The move-aware MockBackend must fall through merge -> empty and consolidate,
    # with no parse fallback.
    prob = BinPacking(BinPackingInstance(sizes=[60, 60, 35, 25], capacity=100.0))
    sol = prob.evaluate(Solution(repr=[0, 1, 2, 2]))
    agent = ModificationAgent(MockBackend(), mode="move")
    out = agent.modify(prob, sol, seed=0)
    assert out.feasible
    assert out.cost == 2.0
    assert out.meta.get("move_kind") == "empty"
    assert out.meta.get("fallback") is None


def test_invalid_modify_mode_raises():
    with pytest.raises(ValueError, match="mode must be"):
        ModificationAgent(MockBackend(), mode="nonsense")


def test_invalid_sideways_rule_raises():
    with pytest.raises(ValueError, match="sideways must be"):
        LLMMetaheuristic(backend=MockBackend(), sideways="nonsense")


def test_invalid_samples_per_move_raises():
    with pytest.raises(ValueError, match="samples_per_move must be"):
        LLMMetaheuristic(backend=MockBackend(), samples_per_move=0)


def test_best_of_n_counts_every_sample_as_an_llm_call():
    # samples_per_move=3 must bill 3 calls per modify step, and stay feasible.
    prob = random_instance(15, capacity=100.0, seed=80)
    one = LLMMetaheuristic(backend=MockBackend(), pop_size=6, generations=4,
                           modify_mode="move", samples_per_move=1).solve(prob, seed=0)
    three = LLMMetaheuristic(backend=MockBackend(), pop_size=6, generations=4,
                             modify_mode="move", samples_per_move=3).solve(prob, seed=0)
    assert three.feasible
    # init calls (pop_size) are shared; the extra come from 3x per modify step.
    assert three.stats["llm_calls"] > one.stats["llm_calls"]
    assert three.stats["fallbacks"] == 0.0


@pytest.mark.parametrize("rule", ["plateau", "concentrate"])
def test_llm_solver_both_acceptance_rules_stay_feasible_and_honest(rule):
    prob = random_instance(18, capacity=100.0, seed=201)
    res = LLMMetaheuristic(backend=MockBackend(), pop_size=6, generations=6,
                           modify_mode="move", sideways=rule).solve(prob, seed=0)
    assert res.feasible
    assert res.stats["fallbacks"] == 0.0  # offline mock never falls back
    assert res.cost <= GreedySolver().solve(prob).cost  # never worse than greedy
