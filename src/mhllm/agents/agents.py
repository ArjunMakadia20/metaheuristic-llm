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
import logging
import random
import re

from ..problems.base import Problem, Solution
from .backend import LLMBackend

log = logging.getLogger("mhllm.agents")

SYSTEM = (
    "You are an expert combinatorial optimization solver. You reason carefully "
    "about constraints and always return a solution as a JSON object with an "
    "'assignment' key mapping each item index to an integer bin index. Return "
    "ONLY the JSON object, no prose."
)

SYSTEM_MOVE = (
    "You are an expert combinatorial optimization solver. You improve a "
    "bin-packing solution by choosing ONE local move. Return ONLY a single JSON "
    "object describing that move, no prose."
)


def _payload(problem: Problem) -> str:
    """The machine-readable instance block every prompt ends with."""
    data = {"sizes": problem.instance.sizes, "capacity": problem.instance.capacity}
    return "```json\n" + json.dumps(data) + "\n```"


def _coerce_bin_index(x) -> int | None:
    """Coerce a single assignment entry to a non-negative bin index, or None.

    A real model returns ints, but also sometimes integral floats (``2.0``) or
    quoted digits (``"2"``). Accept those; reject bools (``True`` is an ``int``
    subclass in Python and would slip through a naive ``isinstance`` check).
    """
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x if x >= 0 else None
    if isinstance(x, float):
        return int(x) if x.is_integer() and x >= 0 else None
    if isinstance(x, str) and x.strip().isdigit():
        return int(x.strip())
    return None


def _validate(arr, n: int, *, max_bins: int | None = None) -> list[int] | None:
    """Return a clean assignment of length ``n`` if ``arr`` qualifies, else None."""
    if not isinstance(arr, list) or len(arr) != n:
        return None
    out: list[int] = []
    for x in arr:
        v = _coerce_bin_index(x)
        if v is None or (max_bins is not None and v >= max_bins):
            return None
        out.append(v)
    return out


def _iter_json_objects(text: str):
    """Yield balanced ``{...}`` substrings, so nested/fenced JSON still parses."""
    depth, start = 0, -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                yield text[start : i + 1]
                start = -1


def _parse_assignment(text: str, n: int) -> list[int] | None:
    """Best-effort extraction of an integer assignment list of length ``n``.

    Defensive by design — a local model may wrap JSON in prose, code fences, or
    a chain-of-thought preamble. Strategy, in order:
      1. Parse the whole (stripped) text as JSON.
      2. Scan every balanced ``{...}`` object for an ``"assignment"`` key.
      3. Fall back to the first bare ``[...]`` list whose values look like bin
         indices (``< n``, so an echoed *sizes* list isn't mistaken for one).
    Returns None when nothing parses; callers must treat None as a visible
    failure, not silently substitute a heuristic without saying so.
    """
    if not text or not text.strip():
        return None

    stripped = text.strip()
    try:
        obj = json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        obj = None
    res = _extract_from_obj(obj, n)
    if res is not None:
        return res

    for chunk in _iter_json_objects(text):
        try:
            obj = json.loads(chunk)
        except (json.JSONDecodeError, ValueError):
            continue
        res = _extract_from_obj(obj, n)
        if res is not None:
            return res

    # Bare list fallback. Require values < n so an echoed item-*sizes* list
    # (values often far larger than the bin count) isn't accepted as bins.
    for m in re.finditer(r"\[[^\[\]]*\]", text, flags=re.DOTALL):
        try:
            arr = json.loads(m.group(0))
        except (json.JSONDecodeError, ValueError):
            continue
        res = _validate(arr, n, max_bins=n)
        if res is not None:
            return res
    return None


def _extract_from_obj(obj, n: int) -> list[int] | None:
    if isinstance(obj, dict) and "assignment" in obj:
        return _validate(obj["assignment"], n)
    if isinstance(obj, list):
        return _validate(obj, n)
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
                log.warning(
                    "[init] no parseable assignment from backend (member %d/%d); "
                    "using random fallback. snippet=%r",
                    j + 1, k, resp.text[:160],
                )
                sol = problem.random_solution(rng)  # safe fallback
                sol.meta["fallback"] = "init_parse"
            else:
                sol = problem.evaluate(Solution(repr=arr, meta={"origin": "init"}))
                if not sol.feasible:
                    sol = RepairAgent(self.backend).repair(problem, sol, seed=seed + j)
                    sol.meta["repaired"] = True
            pool.append(sol)
        return pool


def _bin_loads(problem: Problem, repr_: list[int]) -> list[tuple[int, float]]:
    """``(bin, load)`` pairs, lightest first — the order the report uses."""
    sizes = problem.instance.sizes
    loads: dict[int, float] = {}
    for i, b in enumerate(repr_):
        loads[b] = loads.get(b, 0.0) + sizes[i]
    return sorted(loads.items(), key=lambda kv: kv[1])


def _bin_report(problem: Problem, repr: list[int]) -> tuple[int, str]:
    """Per-bin load report, lightest bin first (the natural merge candidates).

    Giving the model concrete loads and free space — not just the raw
    assignment vector — is what lets a small model reason about *which* bins can
    be combined, instead of guessing.
    """
    sizes = problem.instance.sizes
    cap = problem.instance.capacity
    loads: dict[int, float] = {}
    items: dict[int, list[int]] = {}
    for i, b in enumerate(repr):
        loads[b] = loads.get(b, 0.0) + sizes[i]
        items.setdefault(b, []).append(i)
    lines = []
    for b in sorted(loads, key=lambda b: loads[b]):
        desc = ", ".join(f"item {i}(size {sizes[i]:g})" for i in items[b])
        lines.append(
            f"  bin {b}: load {loads[b]:g}/{cap:g}, free {cap - loads[b]:g}, holds [{desc}]"
        )
    return len(loads), "\n".join(lines)


def _move_payload(problem: Problem, solution: Solution) -> str:
    """Machine-readable block for move mode: instance + current assignment.

    Includes the current ``assignment`` (so the offline MockBackend can pick a
    move) and a neutral ``respond_with`` marker. IMPORTANT: this marker must NOT
    name a specific move family — an earlier value of ``"merge"`` biased the real
    model into emitting merges regardless of the prompt's actual recommendation.
    """
    data = {
        "sizes": problem.instance.sizes,
        "capacity": problem.instance.capacity,
        "assignment": list(solution.repr),
        "respond_with": "one_move",
    }
    return "```json\n" + json.dumps(data) + "\n```"


def _move_hints(problem: Problem, repr_: list[int]) -> tuple[list[tuple[int, int]], int, int | None]:
    """Derived facts the model needs but a small model computes unreliably itself.

    Returns ``(mergeable_pairs, lightest_bin, empty_target)`` where ``empty_target``
    is an emptyable bin (its items all fit into the other bins' gaps), searched
    lightest-first, or ``None`` if no single bin can be emptied. This is *state*,
    not the decision: the arithmetic (which pairs actually fit, which bin can be
    redistributed away) is exactly what an 8B model gets wrong, so we hand it the
    correct facts and let it choose the move. Checking *every* bin — not just the
    lightest — matters: the redistributable bin is often not the lightest one.
    """
    sizes = problem.instance.sizes
    cap = problem.instance.capacity
    loads: dict[int, float] = {}
    for i, b in enumerate(repr_):
        loads[b] = loads.get(b, 0.0) + sizes[i]
    bins = sorted(loads)
    mergeable = [
        (i, j)
        for a, i in enumerate(bins)
        for j in bins[a + 1 :]
        if loads[i] + loads[j] <= cap + 1e-9
    ]
    lightest = min(loads, key=lambda b: loads[b])
    empty_target = None
    for b in sorted(loads, key=lambda b: loads[b]):  # lightest-first, but check all
        if _redistribute_bin(repr_, sizes, cap, b) is not None:
            empty_target = b
            break
    return mergeable, lightest, empty_target


def _move_prompt(problem: Problem, solution: Solution, *, hints: bool = True) -> str:
    """Build the move-mode prompt: instance, per-bin loads, derived hints, menu.

    ``hints=True`` (deployed default) leads with a computed SITUATION — which
    pairs are legally mergeable, whether the lightest bin is emptyable, or the
    blocking item and largest gap. ``hints=False`` gives only the bin report and
    the move menu, so a probe can measure the model's *raw* move-selection
    reasoning without the code doing the arithmetic for it.
    """
    cap = problem.instance.capacity
    n_bins, report = _bin_report(problem, solution.repr)

    if not hints:
        # Raw (no-hint) probe prompt. We surface the *information* a count-reducing
        # move needs — each bin's remaining capacity, and the general rule that a
        # merge or an empty removes a bin — but deliberately DO NOT compute which
        # specific pairs merge or which bin is emptyable, nor hand over a move. The
        # model must still reason out the legal, count-reducing move itself; that is
        # what separates this from the deployed (hints=True) prompt.
        remaining = ", ".join(
            f"bin {b} has {cap - load:g} free"
            for b, load in _bin_loads(problem, solution.repr)
        )
        situation = (
            f"Remaining capacity per bin: {remaining}. Two kinds of move REMOVE a "
            f"bin: (a) MERGE two bins whose loads sum to <= {cap:g} (all of one "
            f"bin's items fit in the other, emptying it); (b) EMPTY a bin by "
            f"redistributing every one of its items into other bins that have "
            f"enough free space. Using the remaining-capacity numbers above, work "
            f"out yourself which bins qualify, then choose ONE move that reduces "
            f"the bin count (or a swap that opens the free space to set one up)."
        )
        return _render_move_prompt(problem, solution, n_bins, report, situation, cap, reason=True)

    mergeable, lightest, empty_target = _move_hints(problem, solution.repr)

    if mergeable:
        pairs = ", ".join(f"[{i}, {j}]" for i, j in mergeable[:6])
        situation = (
            f"These bin pairs CAN be merged right now (their loads sum to <= "
            f"{cap:g}): {pairs}. Pick one and respond with a 'merge'."
        )
    elif empty_target is not None:
        situation = (
            f"No two bins can be merged directly. BUT bin {empty_target} can be "
            f"emptied: its items all fit into the other bins' free space. Respond "
            f'{{"empty": {empty_target}}}.'
        )
    else:
        # Concrete swap guidance: name the blocking item (the lightest bin's
        # largest) and the biggest gap currently available to receive it. These
        # are facts derived from the loads above; the model still chooses the swap.
        sizes = problem.instance.sizes
        loads: dict[int, float] = {}
        members: dict[int, list[int]] = {}
        for i, b in enumerate(solution.repr):
            loads[b] = loads.get(b, 0.0) + sizes[i]
            members.setdefault(b, []).append(i)
        blocker = max(members[lightest], key=lambda i: sizes[i])
        others = [b for b in loads if b != lightest]
        gap_bin = max(others, key=lambda b: cap - loads[b])
        gap = cap - loads[gap_bin]
        situation = (
            f"No two bins merge and no bin can be emptied yet. To empty bin "
            f"{lightest} (lightest) its biggest item — item {blocker} (size "
            f"{sizes[blocker]:g}) — needs a home, but the largest free gap elsewhere "
            f"is only {gap:g} (bin {gap_bin}). Do a 'swap' that grows some bin's free "
            f"space to at least {sizes[blocker]:g} (swap a big item out of a fuller "
            f"bin for a smaller one), so a later turn can 'empty' bin {lightest}. "
            f"Consolidation takes several moves."
        )

    return _render_move_prompt(problem, solution, n_bins, report, situation, cap)


def _render_move_prompt(problem, solution, n_bins, report, situation, cap, *, reason: bool = False) -> str:
    """Assemble the shared move-prompt body (instance, loads, SITUATION, menu).

    ``reason=True`` (raw probe only) forces an explicit redistribution walk-through
    before the final move: for any ``empty`` it considers, the model must list each
    item of the bin, name the specific other bin it would go into, and confirm that
    bin's remaining capacity — then emit the final move JSON last. This tests
    whether the embedded feasibility reasoning is one the model *won't* do (unlocks
    when compelled) or *can't* do. It is prompt-only: the code still merely SCORES
    the final move; it never tells the model whether a move is legal. Default
    ``reason=False`` leaves the deployed (hints=True) prompt byte-for-byte
    unchanged.
    """
    if reason:
        answer = (
            f"Before answering, if you are considering an EMPTY move, WORK IT OUT "
            f"STEP BY STEP first, in plain text: pick the bin to empty; then for "
            f"EACH item in that bin, name the specific other bin you would move it "
            f"into and check that bin's remaining free space is >= the item's size "
            f"(update the free space as you place each item). If every item finds a "
            f"home, the empty is legal; if any item has no bin with room, it is not "
            f"— pick a different move. AFTER the walk-through, emit your final choice "
            f"as the LAST line: exactly ONE JSON object from this menu, nothing after it:\n"
        )
    else:
        answer = (
            f"Every move is capacity-checked in code, so an illegal move is rejected — "
            f"aim for a LEGAL, USEFUL one. Respond with ONLY one JSON object, no prose:\n"
        )
    return (
        f"{problem.describe()}\n\n"
        f"CURRENT SOLUTION uses {n_bins} bins. Bin loads (lightest first):\n"
        f"{report}\n\n"
        f"SITUATION: {situation}\n\n"
        f"{answer}"
        f'  {{"merge": [i, j]}}   empty bin j into bin i (needs load[i]+load[j] <= {cap:g}); count -1\n'
        f'  {{"empty": b}}        redistribute all of bin b\'s items into other bins\' gaps; count -1\n'
        f'  {{"swap": [a, b]}}    exchange item a and item b (different bins); count unchanged, opens gaps\n'
        f'  {{"move": {{"item": k, "to": j}}}}   move item k into bin j\n\n'
        f"{_move_payload(problem, solution)}"
    )


def _extract_move_from_obj(obj):
    """Pull one move tuple out of a JSON object, or None.

    Recognised move families (checked in priority order):

    * ``("merge", (i, j))``  from ``{"merge": [i, j]}`` — empty bin j into bin i.
    * ``("empty", (b,))``    from ``{"empty": b}`` — redistribute bin b's items
      into the OTHER existing bins (a compound, count-dropping move applied in
      code). The single-integer output a small model can't botch.
    * ``("swap", (a, b))``   from ``{"swap": [a, b]}`` — exchange items a and b,
      which sit in different bins. A cost-neutral plateau move that reshuffles
      free space so a subsequent ``empty``/``merge`` becomes possible — the key
      to escaping FFD's single-move local optimum.
    * ``("move", (item, to))`` from ``{"move": {"item": k, "to": j}}`` — relocate.
    """
    if not isinstance(obj, dict):
        return None
    if "merge" in obj:
        arr = obj["merge"]
        if isinstance(arr, list) and len(arr) == 2:
            i, j = _coerce_bin_index(arr[0]), _coerce_bin_index(arr[1])
            if i is not None and j is not None:
                return ("merge", (i, j))
    if "empty" in obj:
        b = _coerce_bin_index(obj["empty"])
        if b is not None:
            return ("empty", (b,))
    if "swap" in obj:
        arr = obj["swap"]
        if isinstance(arr, list) and len(arr) == 2:
            a, b = _coerce_bin_index(arr[0]), _coerce_bin_index(arr[1])
            if a is not None and b is not None:
                return ("swap", (a, b))
    if isinstance(obj.get("move"), dict):
        mv = obj["move"]
        k, j = _coerce_bin_index(mv.get("item")), _coerce_bin_index(mv.get("to"))
        if k is not None and j is not None:
            return ("move", (k, j))
    return None


def _parse_move(text: str):
    """Best-effort extraction of a single move from a model response, else None.

    Defensive like ``_parse_assignment``: try the whole text, then every balanced
    ``{...}`` object. The output is tiny (two integers), which is the whole point
    of move mode — far less for a small model to get wrong than a full n-int
    assignment.
    """
    if not text or not text.strip():
        return None
    candidates = [text.strip()]
    candidates.extend(_iter_json_objects(text))
    for chunk in candidates:
        try:
            obj = json.loads(chunk)
        except (json.JSONDecodeError, ValueError):
            continue
        move = _extract_move_from_obj(obj)
        if move is not None:
            return move
    return None


def _redistribute_bin(repr_: list[int], sizes, cap: float, target: int) -> list[int] | None:
    """Empty ``target`` by packing its items into the OTHER existing bins.

    Deterministic first-fit-decreasing (largest item first, into the fullest bin
    that still has room). No new bin is ever opened, so a success strictly drops
    the bin count. Returns the new assignment, or None if any item cannot be
    placed without exceeding capacity.
    """
    loads: dict[int, float] = {}
    members: list[int] = []
    for i, b in enumerate(repr_):
        loads[b] = loads.get(b, 0.0) + sizes[i]
        if b == target:
            members.append(i)
    others = [b for b in loads if b != target]
    if not members or not others:
        return None
    new = list(repr_)
    # Largest items first; each into the fullest feasible bin (best-fit-decreasing),
    # which tends to close gaps tightly and leaves the most room for the rest.
    for it in sorted(members, key=lambda i: -sizes[i]):
        dest = None
        for b in sorted(others, key=lambda b: -loads[b]):
            if loads[b] + sizes[it] <= cap + 1e-9:
                dest = b
                break
        if dest is None:
            return None
        loads[dest] += sizes[it]
        new[it] = dest
    return new


def _apply_move(problem: Problem, solution: Solution, move) -> tuple[Solution | None, str]:
    """Validate and apply a move in code; feasibility is guaranteed by construction.

    Returns ``(new_solution, "applied")`` if the move is legal, else
    ``(None, reason)`` where reason is one of ``same_bin``, ``unknown_bin``,
    ``exceeds_capacity``, ``bad_item``, ``no_op``, ``no_room``. Because every
    capacity check happens here, the model can never produce an infeasible full
    solution — the core advantage of move mode over re-emitting a whole
    assignment. The richer families (``swap``, ``empty``) let the search escape
    the single-merge local optimum that FFD sits in: a cost-neutral ``swap``
    reshuffles free space, and ``empty`` then redistributes a whole bin away.
    """
    kind, data = move
    sizes = problem.instance.sizes
    cap = problem.instance.capacity
    repr_ = list(solution.repr)
    loads: dict[int, float] = {}
    for i, b in enumerate(repr_):
        loads[b] = loads.get(b, 0.0) + sizes[i]

    if kind == "merge":
        i, j = data
        if i == j:
            return None, "same_bin"
        if i not in loads or j not in loads:
            return None, "unknown_bin"
        if loads[i] + loads[j] > cap + 1e-9:
            return None, "exceeds_capacity"
        new = [i if b == j else b for b in repr_]  # empty bin j into bin i
    elif kind == "empty":
        (b,) = data
        if b not in loads:
            return None, "unknown_bin"
        new = _redistribute_bin(repr_, sizes, cap, b)
        if new is None:
            return None, "no_room"
    elif kind == "swap":
        a, b = data
        if not (0 <= a < len(repr_)) or not (0 <= b < len(repr_)):
            return None, "bad_item"
        ba, bb = repr_[a], repr_[b]
        if ba == bb:
            return None, "same_bin"
        # Exchange items a and b; both destination bins must stay within capacity.
        if loads[ba] - sizes[a] + sizes[b] > cap + 1e-9:
            return None, "exceeds_capacity"
        if loads[bb] - sizes[b] + sizes[a] > cap + 1e-9:
            return None, "exceeds_capacity"
        new = list(repr_)
        new[a], new[b] = bb, ba
    else:  # "move"
        k, j = data
        if not (0 <= k < len(repr_)):
            return None, "bad_item"
        if repr_[k] == j:
            return None, "no_op"
        if loads.get(j, 0.0) + sizes[k] > cap + 1e-9:
            return None, "exceeds_capacity"
        new = list(repr_)
        new[k] = j

    sol = problem.evaluate(
        Solution(repr=new, meta={"origin": "modify_move", "move_status": "applied", "move_kind": kind})
    )
    return sol, "applied"


class ModificationAgent:
    """Refine an existing solution — the LLM analogue of a local-search move.

    Two modes:

    * ``mode="move"`` (default) — the model returns a single move as tiny JSON
      (``{"merge": [i, j]}`` or ``{"move": {"item": k, "to": j}}``) which the
      code validates against capacity and applies. Feasibility is guaranteed by
      construction, so the model never emits an infeasible full solution.
    * ``mode="assignment"`` — the model re-emits the entire n-int assignment.
      Kept for the ablation: an 8B model tends to make arithmetic errors on the
      full vector (its proposals overflow and get repaired), which is exactly
      what move mode avoids.
    """

    def __init__(self, backend: LLMBackend, mode: str = "move"):
        if mode not in ("move", "assignment"):
            raise ValueError(f"mode must be 'move' or 'assignment', got {mode!r}")
        self.backend = backend
        self.mode = mode

    def modify(self, problem: Problem, solution: Solution, *, seed: int = 0) -> Solution:
        if self.mode == "assignment":
            return self._modify_assignment(problem, solution, seed=seed)
        return self._modify_move(problem, solution, seed=seed)

    def _modify_move(self, problem: Problem, solution: Solution, *, seed: int = 0) -> Solution:
        prompt = _move_prompt(problem, solution)
        resp = self.backend.complete(prompt, system=SYSTEM_MOVE, seed=seed)
        move = _parse_move(resp.text)
        if move is None:
            log.warning(
                "[modify] no parseable assignment or move from backend; keeping "
                "incumbent (this LLM call produced nothing usable). snippet=%r",
                resp.text[:160],
            )
            out = solution.copy()
            out.meta["fallback"] = "modify_parse"
            return out
        applied, status = _apply_move(problem, solution, move)
        if applied is None:
            # Well-formed but not a legal/useful move: keep the incumbent. This is
            # NOT a fallback (the model produced valid JSON) — track it separately.
            out = solution.copy()
            out.meta["move_status"] = "rejected"
            out.meta["move_reject_reason"] = status
            return out
        return applied

    def _modify_assignment(self, problem: Problem, solution: Solution, *, seed: int = 0) -> Solution:
        n = problem.instance.n
        cap = problem.instance.capacity
        n_bins, report = _bin_report(problem, solution.repr)
        prompt = (
            f"{problem.describe()}\n\n"
            f"CURRENT SOLUTION uses {n_bins} bins. Bin loads (lightest first):\n"
            f"{report}\n\n"
            f"GOAL: return a new assignment that uses FEWER bins than {n_bins}.\n"
            f"Key rule: if two bins have loads that sum to <= {cap:g}, every item "
            f"in one bin fits into the other, so one bin becomes empty. Work from "
            f"the lightest bins: try to empty at least one by moving its items into "
            f"other bins that have enough free space. No bin may exceed {cap:g}.\n\n"
            f"Worked example (capacity 100):\n"
            f"  bin 2: load 45, holds [item a(size 20), item b(size 25)]\n"
            f"  bin 0: load 50, holds [item c(size 50)]\n"
            f"  45 + 50 = 95 <= 100, so move items a and b into bin 0. Now bin 0 has "
            f"load 95 and bin 2 is empty — the bin count drops by one.\n\n"
            f"Return STRICT JSON ONLY (no prose), an array of exactly {n} integers "
            f"where element i is the 0-based bin index of item i:\n"
            f'{{"assignment": [...]}}\n\n'
            f"{_payload(problem)}"
        )
        resp = self.backend.complete(prompt, system=SYSTEM, seed=seed)
        arr = _parse_assignment(resp.text, n)
        if arr is None:
            log.warning(
                "[modify] no parseable assignment from backend; keeping incumbent "
                "(this LLM call produced nothing usable). snippet=%r",
                resp.text[:160],
            )
            out = solution.copy()
            out.meta["fallback"] = "modify_parse"
            return out
        cand = problem.evaluate(Solution(repr=arr, meta={"origin": "modify"}))
        if not cand.feasible:
            cand = RepairAgent(self.backend).repair(problem, cand, seed=seed)
            cand.meta["repaired"] = True
        return cand


class RepairAgent:
    """Turn an infeasible solution into a feasible one.

    Feasibility-preserving: only items sitting in over-capacity bins are moved,
    largest-first, into bins that have room (opening a new bin as a last
    resort). Bins that were already within capacity are left intact, so a
    near-miss consolidation from the model is *repaired*, not discarded and
    replaced by a from-scratch first-fit (which was often worse than greedy).
    Always terminates feasible because any item can open its own bin.
    """

    def __init__(self, backend: LLMBackend):
        self.backend = backend

    def repair(self, problem: Problem, solution: Solution, *, seed: int = 0) -> Solution:
        sizes = problem.instance.sizes
        cap = problem.instance.capacity
        assignment = list(solution.repr)

        loads: dict[int, float] = {}
        members: dict[int, list[int]] = {}
        for i, b in enumerate(assignment):
            loads[b] = loads.get(b, 0.0) + sizes[i]
            members.setdefault(b, []).append(i)

        # Evict items (largest first) from each overflowing bin until it fits.
        displaced: list[int] = []
        for b in list(loads):
            for i in sorted(members[b], key=lambda i: -sizes[i]):
                if loads[b] <= cap + 1e-9:
                    break
                loads[b] -= sizes[i]
                displaced.append(i)

        # First-fit-decreasing the displaced items into any bin with room. The
        # capacity check means an evicted item never returns to the bin that
        # overflowed, so the result is guaranteed feasible.
        for i in sorted(displaced, key=lambda i: -sizes[i]):
            placed = False
            for b in sorted(loads):
                if loads[b] + sizes[i] <= cap + 1e-9:
                    assignment[i] = b
                    loads[b] += sizes[i]
                    placed = True
                    break
            if not placed:
                new_b = max(loads) + 1 if loads else 0
                assignment[i] = new_b
                loads[new_b] = sizes[i]

        return problem.evaluate(Solution(repr=assignment, meta={"origin": "repair"}))
