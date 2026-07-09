"""LLM backend abstraction.

The whole point of decoupling this: your agents are written against
``LLMBackend.complete(...)`` and don't care whether a real model or a
deterministic mock answers. That means:

* the full test suite and benchmarks run offline, with no API key and no cost;
* swapping in a real model is a one-line change;
* results are reproducible in CI.

``MockBackend`` doesn't call any model. It runs a cheap local heuristic and
emits output in exactly the format the real agents expect, so the surrounding
machinery (parsing, repair, benchmarking) is exercised end-to-end.
"""

from __future__ import annotations

import json
import logging
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

log = logging.getLogger("mhllm.backend")


@dataclass
class LLMResponse:
    text: str
    #: Bookkeeping so the benchmark can report token/latency cost later.
    meta: dict = field(default_factory=dict)


class LLMBackend(ABC):
    name: str = "abstract-backend"

    @abstractmethod
    def complete(self, prompt: str, *, system: str = "", seed: int = 0) -> LLMResponse:
        ...


class MockBackend(LLMBackend):
    """Offline stand-in. Produces valid, parseable output via a local heuristic.

    It reads the item sizes and capacity out of the prompt's embedded JSON
    payload (the agents always include one) and returns a first-fit-decreasing
    packing. This is intentionally 'dumb but valid': it lets you develop and
    test the entire pipeline, then measure what a real model adds on top.
    """

    name = "mock"

    def complete(self, prompt: str, *, system: str = "", seed: int = 0) -> LLMResponse:
        payload = _extract_json_payload(prompt)
        rng = random.Random(seed)
        # Move mode: the payload carries the current assignment and asks for a
        # single move. Priority mirrors the real strategy — a direct merge if one
        # exists, else empty the lightest redistributable bin, else a legal swap,
        # else a harmless no-op. Every branch is well-formed JSON, so the
        # move-parsing/applying machinery is exercised with no parse fallback.
        if payload and payload.get("respond_with") == "one_move" and "sizes" in payload:
            assignment = payload.get("assignment", [])
            sizes, cap = payload["sizes"], payload["capacity"]
            merge = _mock_merge(assignment, sizes, cap)
            if merge is not None:
                return LLMResponse(text=json.dumps({"merge": merge}), meta={"backend": "mock"})
            b = _mock_empty(assignment, sizes, cap)
            if b is not None:
                return LLMResponse(text=json.dumps({"empty": b}), meta={"backend": "mock"})
            swap = _mock_swap(assignment, sizes, cap)
            if swap is not None:
                return LLMResponse(text=json.dumps({"swap": swap}), meta={"backend": "mock"})
            first_bin = assignment[0] if assignment else 0
            return LLMResponse(
                text=json.dumps({"move": {"item": 0, "to": first_bin}}), meta={"backend": "mock"}
            )
        if payload and "sizes" in payload and "capacity" in payload:
            assignment = _ffd(payload["sizes"], payload["capacity"], rng, jitter="jitter" in prompt)
            return LLMResponse(text=json.dumps({"assignment": assignment}), meta={"backend": "mock"})
        # Fallback: echo an empty structure the parser can handle gracefully.
        return LLMResponse(text=json.dumps({"assignment": []}), meta={"backend": "mock"})


class AnthropicBackend(LLMBackend):
    """Real backend using the Anthropic Messages API — INTENTIONALLY DISABLED.

    This project is committed to being zero-cost: the only live backend is
    :class:`OllamaBackend` (local, free) and the only offline one is
    :class:`MockBackend`. The Anthropic path is a paid API, so instantiation is
    blocked. The class is kept purely as a design illustration of how a hosted
    backend would slot into the same ``LLMBackend.complete`` interface — the
    ``complete`` method below is never reachable because ``__init__`` raises.
    """

    name = "anthropic"

    def __init__(self, model: str = "claude-sonnet-4-6", max_tokens: int = 2048):
        raise RuntimeError(
            "AnthropicBackend is intentionally disabled to keep this project "
            "zero-cost. Use OllamaBackend (local) or MockBackend (offline) instead."
        )

    def complete(self, prompt: str, *, system: str = "", seed: int = 0) -> LLMResponse:  # pragma: no cover - unreachable illustration
        # Unreachable: __init__ always raises. Shown only to document the shape
        # a hosted-API backend would take.
        import anthropic

        client = anthropic.Anthropic()
        msg = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system or "You are an expert combinatorial optimization solver.",
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(block.text for block in msg.content if block.type == "text")
        return LLMResponse(
            text=text,
            meta={
                "backend": "anthropic",
                "model": self.model,
                "input_tokens": msg.usage.input_tokens,
                "output_tokens": msg.usage.output_tokens,
            },
        )


class OllamaBackend(LLMBackend):
    """Real backend using a locally-hosted model served by Ollama.

    This is the zero-cost, fully-private option: the model runs on your own
    machine (GPU or CPU) via Ollama's local server on ``localhost:11434``. No
    API key, no billing, no data leaving the machine.

    Setup:
        1. Install Ollama (https://ollama.com/download)
        2. Pull a model:  ollama pull qwen3:8b
        3. Ollama serves automatically in the background.

    Only depends on the standard library (``urllib``), so nothing extra to
    install for the HTTP call itself.
    """

    name = "ollama"

    def __init__(
        self,
        model: str = "qwen3:8b",
        host: str = "http://localhost:11434",
        timeout: float = 120.0,
        num_predict: int = 1024,
        temperature: float = 0.4,
    ):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        # Hard cap on generated tokens. Even if a model ignored ``think=False``
        # this bounds a runaway "thinking" transcript instead of letting it hang
        # until the socket times out (which crashed the pre-fix benchmark).
        self.num_predict = num_predict
        self.temperature = temperature

    def complete(self, prompt: str, *, system: str = "", seed: int = 0) -> LLMResponse:
        import urllib.error
        import urllib.request

        # Use /api/chat (not /api/generate): the chat endpoint reliably honors a
        # top-level ``think: false`` for qwen3, while generate has been observed
        # to ignore it and burn the whole token budget on hidden reasoning,
        # returning an empty answer. See CLAUDE.md "thinking-mode fix".
        body = {
            "model": self.model,
            "think": False,  # top-level, NOT inside options — this is the switch
            "stream": False,
            "messages": [
                {"role": "system", "content": system or "You are an expert combinatorial optimization solver."},
                {"role": "user", "content": prompt},
            ],
            "options": {
                # Low temperature keeps the agent's proposals stable/parseable.
                "temperature": self.temperature,
                "seed": seed,
                "num_predict": self.num_predict,
            },
        }
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:  # pragma: no cover - environment dependent
            detail = e.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(
                f"Ollama returned HTTP {e.code} for {self.host}/api/chat. "
                f"If it mentions 'think', your Ollama predates top-level thinking "
                f"control — upgrade Ollama. Detail: {detail}"
            ) from e
        except (urllib.error.URLError, TimeoutError) as e:  # pragma: no cover - environment dependent
            raise RuntimeError(
                f"Could not reach Ollama at {self.host} within {self.timeout}s. "
                f"Is it running ('ollama serve') and is the model pulled? "
                f"Original error: {e}"
            ) from e

        text = payload.get("message", {}).get("content", "") or ""
        done_reason = payload.get("done_reason", "")
        # Visible failure surface: an empty answer or a truncated-by-cap answer
        # means this call did NOT usefully use the model. Never let that pass
        # silently — the whole point of a --ollama run is that the model ran.
        if not text.strip():
            log.warning(
                "Ollama returned an EMPTY response (done_reason=%r, eval_count=%s). "
                "The agent will fall back to a heuristic for this call.",
                done_reason, payload.get("eval_count", 0),
            )
        elif done_reason == "length":
            log.warning(
                "Ollama response hit the num_predict=%d cap (truncated). "
                "The JSON may be incomplete; raise num_predict if this recurs.",
                self.num_predict,
            )
        return LLMResponse(
            text=text,
            meta={
                "backend": "ollama",
                "model": self.model,
                "done_reason": done_reason,
                "empty": not text.strip(),
                "eval_count": payload.get("eval_count", 0),
                "prompt_eval_count": payload.get("prompt_eval_count", 0),
            },
        )


# --- helpers ------------------------------------------------------------
def _mock_merge(assignment: list[int], sizes: list[float], capacity: float) -> list[int] | None:
    """Return two bin indices [i, j] whose loads fit together, or None.

    The offline stand-in for 'the model picked a valid merge': pick the two
    lightest bins that can be combined without exceeding capacity.
    """
    loads: dict[int, float] = {}
    for i, b in enumerate(assignment):
        loads[b] = loads.get(b, 0.0) + sizes[i]
    order = sorted(loads, key=lambda b: loads[b])
    for a in range(len(order)):
        for c in range(a + 1, len(order)):
            i, j = order[a], order[c]
            if loads[i] + loads[j] <= capacity + 1e-9:
                return [i, j]
    return None


def _mock_empty(assignment: list[int], sizes: list[float], capacity: float) -> int | None:
    """Return the lightest bin whose items all fit (FFD) into the other bins, else None.

    Offline stand-in for 'the model chose a bin to empty'. Mirrors the code-side
    redistribution: largest item first into the fullest feasible other bin.
    """
    loads: dict[int, float] = {}
    members: dict[int, list[int]] = {}
    for i, b in enumerate(assignment):
        loads[b] = loads.get(b, 0.0) + sizes[i]
        members.setdefault(b, []).append(i)
    for target in sorted(loads, key=lambda b: loads[b]):  # lightest first
        others = {b: loads[b] for b in loads if b != target}
        if not others:
            continue
        ok = True
        for it in sorted(members[target], key=lambda i: -sizes[i]):
            dest = next((b for b in sorted(others, key=lambda b: -others[b])
                         if others[b] + sizes[it] <= capacity + 1e-9), None)
            if dest is None:
                ok = False
                break
            others[dest] += sizes[it]
        if ok:
            return target
    return None


def _mock_swap(assignment: list[int], sizes: list[float], capacity: float) -> list[int] | None:
    """Return two item indices [a, b] in different bins whose exchange stays feasible.

    Offline stand-in for a plateau swap. Deterministic: the first feasible
    cross-bin pair in index order.
    """
    loads: dict[int, float] = {}
    for i, b in enumerate(assignment):
        loads[b] = loads.get(b, 0.0) + sizes[i]
    n = len(assignment)
    for a in range(n):
        for b in range(a + 1, n):
            ba, bb = assignment[a], assignment[b]
            if ba == bb or sizes[a] == sizes[b]:
                continue
            if (loads[ba] - sizes[a] + sizes[b] <= capacity + 1e-9
                    and loads[bb] - sizes[b] + sizes[a] <= capacity + 1e-9):
                return [a, b]
    return None


def _extract_json_payload(prompt: str) -> dict | None:
    """Pull the last ```json ... ``` block out of a prompt, if present."""
    marker = "```json"
    if marker not in prompt:
        return None
    try:
        chunk = prompt.rsplit(marker, 1)[1].split("```", 1)[0]
        return json.loads(chunk)
    except (IndexError, json.JSONDecodeError):
        return None


def _ffd(sizes: list[float], capacity: float, rng: random.Random, *, jitter: bool) -> list[int]:
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i])
    if jitter:  # let modification prompts nudge the order for diversity
        cut = rng.randrange(len(order)) if order else 0
        order = order[cut:] + order[:cut]
    bins: list[float] = []
    assignment = [0] * len(sizes)
    for item in order:
        s = sizes[item]
        placed = False
        for b, load in enumerate(bins):
            if load + s <= capacity + 1e-9:
                bins[b] += s
                assignment[item] = b
                placed = True
                break
        if not placed:
            bins.append(s)
            assignment[item] = len(bins) - 1
    return assignment
