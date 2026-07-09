"""Fair-operator probe: is qwen3:8b's move SELECTION better than chance?

The full-pipeline result is that llm_metaheuristic ties greedy FFD. That tie could
mean two very different things: (a) the model reasons well but FFD's local optimum
gives it nothing to improve, or (b) the model adds no real intelligence and merely
avoids harmful moves. This probe separates them by scoring the move operator on
states that are NOT local optima — where at least one single bin-reducing move
provably exists — so a genuinely smart operator should find it.

TEST SET (reproducible). For a grid of sizes and seeds we build a *random*
shuffled-first-fit packing (`problem.random_solution`), which is typically
suboptimal, and keep it only if enumerating the whole single-move neighbourhood
(merge / empty / swap / relocate-to-existing-bin) turns up at least one move that
strictly reduces the bin count. Everything is seeded, so the set is fixed.

PICKERS
  greedy   — deterministic best single move (upper bound; ~100% by construction).
  random   — uniform over the legal single-move neighbourhood (the no-intelligence
             baseline; its expected hit-rate is the neighbourhood's improving-move
             base rate, printed as `base_rate`).
  llm_hint — the DEPLOYED operator prompt, which pre-computes and hands the model
             the legal merges / emptyable bin. A high score here can be the prompt,
             not the model — which is why we also run:
  llm_raw  — the same model with only the bin-load report and the move menu, no
             computed hints. This is the model's RAW move-selection reasoning.

METRIC. Over states where an improving move exists: `hit_rate` = fraction on which
the picker's chosen move strictly reduces the bin count; `avg_dbins` = mean bins
removed by the chosen move (0 for a neutral/illegal pick). For the LLM, a parse
fallback does not count as the model selecting (excluded from its denominator and
reported separately); an illegal (rejected) move DOES count as a miss.

Zero-cost: MockBackend (offline) or local OllamaBackend only.

    python examples/operator_probe.py --backend mock                 # validate harness
    python examples/operator_probe.py --backend ollama --n-states 40 # real qwen3:8b
"""

from __future__ import annotations

import argparse
import random
import statistics

from mhllm import GreedySolver, MockBackend, random_instance
from mhllm.agents.agents import SYSTEM_MOVE, _apply_move, _move_prompt, _parse_move
from mhllm.problems.base import Solution
from mhllm.solvers.llm_solver import _concentration


def legal_moves(problem, sol):
    """All single moves that apply cleanly, as (move, child, dbins) with
    dbins = bins removed (parent.cost - child.cost)."""
    repr_ = sol.repr
    bins = sorted(set(repr_))
    n = len(repr_)
    cands = []
    for a in range(len(bins)):
        for b in range(a + 1, len(bins)):
            cands.append(("merge", (bins[a], bins[b])))
    for b in bins:
        cands.append(("empty", (b,)))
    for i in range(n):
        for j in range(i + 1, n):
            if repr_[i] != repr_[j]:
                cands.append(("swap", (i, j)))
    for k in range(n):
        for b in bins:
            if b != repr_[k]:
                cands.append(("move", (k, b)))
    out = []
    for mv in cands:
        child, status = _apply_move(problem, sol, mv)
        if status == "applied":
            out.append((mv, child, sol.cost - child.cost))
    return out


def make_test_states(sizes, n_states, seed0):
    """Reproducible suboptimal states with >=1 improving single move.

    Random shuffled-first-fit packings; kept if the single-move neighbourhood
    contains a bin-reducing move. These naturally have `empty`-type improving
    moves (a redistributable bin), rarely mergeable pairs."""
    states, s = [], seed0
    while len(states) < n_states:
        n = sizes[len(states) % len(sizes)]
        prob = random_instance(n, capacity=100.0, seed=1000 + s)
        sol = prob.random_solution(random.Random(s))
        moves = legal_moves(prob, sol)
        if any(d > 0 for _, _, d in moves):
            states.append((prob, sol, moves))
        s += 1
    return states


def make_merge_states(sizes, n_states, seed0):
    """Reproducible states that have an improving *merge*.

    Take an FFD packing and move the smallest item of a random multi-item bin
    into a fresh bin. Merging that singleton back is always legal (its item came
    from that bin) and reduces the count — a guaranteed improving merge — so this
    isolates whether the model can pick a merge when a merge is the answer."""
    states, s = [], seed0
    while len(states) < n_states:
        n = sizes[len(states) % len(sizes)]
        prob = random_instance(n, capacity=100.0, seed=1000 + s)
        repr_ = list(GreedySolver().solve(prob).best.repr)
        rng = random.Random(s)
        members: dict[int, list[int]] = {}
        for i, b in enumerate(repr_):
            members.setdefault(b, []).append(i)
        multi = [b for b, its in members.items() if len(its) >= 2]
        if multi:
            b = rng.choice(multi)
            item = min(members[b], key=lambda i: prob.instance.sizes[i])
            repr_[item] = max(repr_) + 1
            sol = prob.evaluate(Solution(repr=repr_))
            moves = legal_moves(prob, sol)
            if any(d > 0 and m[0] == "merge" for m, _c, d in moves):
                states.append((prob, sol, moves))
        s += 1
    return states


def pick_greedy(problem, sol, moves):
    # best bins-removed, tie-break on higher fill concentration.
    mv, child, d = max(moves, key=lambda t: (t[2], _concentration(problem, t[1].repr)))
    return d


def pick_random(problem, sol, moves, rng):
    mv, child, d = rng.choice(moves)
    return d


def pick_random_family(problem, sol, moves, rng):
    """Uniform over families present, then uniform within — a stronger control
    that mirrors the LLM's 'pick a family, then operands' structure (so merges
    and empties are not drowned out by the O(n^2) swap moves)."""
    by_fam: dict[str, list] = {}
    for mv, child, d in moves:
        by_fam.setdefault(mv[0], []).append(d)
    fam = rng.choice(sorted(by_fam))
    return rng.choice(by_fam[fam])


def pick_llm(problem, sol, backend, *, hints):
    """Return (dbins, fallback, rejected). dbins is bins removed by the model's
    chosen move; 0 if the move is illegal (rejected) or a fallback."""
    prompt = _move_prompt(problem, sol, hints=hints)
    try:
        resp = backend.complete(prompt, system=SYSTEM_MOVE, seed=0)
    except Exception:
        # A transient Ollama timeout is a non-response: count as a fallback (the
        # model did not select), don't kill the run.
        return 0.0, True, False
    mv = _parse_move(resp.text)
    if mv is None:
        return 0.0, True, False
    child, status = _apply_move(problem, sol, mv)
    if child is None:
        return 0.0, False, True
    return sol.cost - child.cost, False, False


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", choices=["mock", "ollama"], default="mock")
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--sizes", type=int, nargs="+", default=[12, 15, 18])
    ap.add_argument("--n-states", type=int, default=40)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--set", choices=["random", "merge"], default="random",
                    help="random = empty-improving states; merge = states with an improving merge.")
    args = ap.parse_args()

    backend = MockBackend()
    if args.backend == "ollama":
        from mhllm import OllamaBackend
        backend = OllamaBackend(model=args.model)

    gen = make_merge_states if args.set == "merge" else make_test_states
    states = gen(args.sizes, args.n_states, args.seed0)
    base_rates = [sum(1 for _, _, d in mv if d > 0) / len(mv) for _, _, mv in states]
    fam_counts: dict[str, int] = {}
    for _, _, mv in states:
        for m, _c, d in mv:
            if d > 0:
                fam_counts[m[0]] = fam_counts.get(m[0], 0) + 1
    print(f"Backend: {backend.name}   test states: {len(states)} "
          f"(sizes {args.sizes}, all with >=1 improving move)")
    print(f"neighbourhood base rate (improving moves / legal moves): "
          f"mean {statistics.mean(base_rates):.3f}")
    print(f"improving-move families across the set: {dict(sorted(fam_counts.items()))}\n")

    rng = random.Random(12345)
    # Deterministic-picker deltas (one number per state).
    greedy_d = [pick_greedy(p, s, m) for p, s, m in states]
    random_d = [pick_random(p, s, m, rng) for p, s, m in states]
    randfam_d = [pick_random_family(p, s, m, rng) for p, s, m in states]

    # LLM: per-state (dbins, fallback, rejected) for each prompt variant.
    if backend.name != "mock":
        print(f"Querying {args.model}: {len(states)} states x 2 prompt variants "
              f"({2 * len(states)} calls)...", flush=True)
    hint = [pick_llm(p, s, backend, hints=True) for p, s, m in states]
    raw = [pick_llm(p, s, backend, hints=False) for p, s, m in states]

    def det_row(name, ds):
        hit = sum(1 for d in ds if d > 0) / len(ds)
        return name, len(ds), hit, statistics.mean(ds), 0, 0

    def llm_row(name, recs):
        # A parse fallback does not count as the model selecting: exclude it.
        scored = [d for d, fb, rej in recs if not fb]
        fb = sum(1 for _, f, _ in recs if f)
        rej = sum(1 for _, _, r in recs if r)
        n = len(scored)
        hit = sum(1 for d in scored if d > 0) / n if n else 0.0
        avg = statistics.mean(scored) if scored else 0.0
        return name, n, hit, avg, fb, rej

    rows = [
        det_row("greedy      (upper bd)", greedy_d),
        det_row("random_unif (baseline)", random_d),
        det_row("random_fam  (stronger)", randfam_d),
        llm_row("llm_hint    (deployed)", hint),
        llm_row("llm_raw     (no hints)", raw),
    ]

    print(f"{'picker':22s} {'N':>3} {'hit_rate':>9} {'avg_dbins':>10} {'fallbacks':>9} {'rejected':>8}")
    print("-" * 66)
    for name, n, hit, avg, fb, rej in rows:
        print(f"{name:22s} {n:3d} {hit:9.3f} {avg:10.3f} {fb:9d} {rej:8d}")
    print(f"\nbase_rate (random's expected hit_rate) = mean improving/legal moves = "
          f"{statistics.mean(base_rates):.3f}")
    print("hit_rate = fraction of states where the chosen move removes >=1 bin.")
    print("avg_dbins = mean bins removed by the chosen move (0 = neutral/illegal).")


if __name__ == "__main__":
    main()
