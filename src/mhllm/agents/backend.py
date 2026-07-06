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
import os
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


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
        if payload and "sizes" in payload and "capacity" in payload:
            assignment = _ffd(payload["sizes"], payload["capacity"], rng, jitter="jitter" in prompt)
            return LLMResponse(text=json.dumps({"assignment": assignment}), meta={"backend": "mock"})
        # Fallback: echo an empty structure the parser can handle gracefully.
        return LLMResponse(text=json.dumps({"assignment": []}), meta={"backend": "mock"})


class AnthropicBackend(LLMBackend):
    """Real backend using the Anthropic Messages API.

    Requires ``pip install anthropic`` and an ``ANTHROPIC_API_KEY`` env var.
    Kept import-light so the package works without the SDK installed.
    """

    name = "anthropic"

    def __init__(self, model: str = "claude-sonnet-4-6", max_tokens: int = 2048):
        try:
            import anthropic  # noqa: F401
        except ImportError as e:  # pragma: no cover - only hit without the SDK
            raise ImportError(
                "The 'anthropic' package is required for AnthropicBackend. "
                "Install it with: pip install anthropic"
            ) from e
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("Set the ANTHROPIC_API_KEY environment variable.")
        import anthropic

        self._client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens

    def complete(self, prompt: str, *, system: str = "", seed: int = 0) -> LLMResponse:  # pragma: no cover
        msg = self._client.messages.create(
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
    ):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def complete(self, prompt: str, *, system: str = "", seed: int = 0) -> LLMResponse:
        import urllib.error
        import urllib.request

        body = {
            "model": self.model,
            "prompt": prompt,
            "system": system or "You are an expert combinatorial optimization solver.",
            "stream": False,
            "options": {
                # Low temperature keeps the agent's proposals stable/parseable.
                "temperature": 0.4,
                "seed": seed,
            },
        }
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.host}/api/generate",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:  # pragma: no cover - environment dependent
            raise RuntimeError(
                f"Could not reach Ollama at {self.host}. Is it running? "
                f"Try 'ollama serve' or check the app is open. Original error: {e}"
            ) from e

        return LLMResponse(
            text=payload.get("response", ""),
            meta={
                "backend": "ollama",
                "model": self.model,
                "eval_count": payload.get("eval_count", 0),
                "prompt_eval_count": payload.get("prompt_eval_count", 0),
            },
        )


# --- helpers ------------------------------------------------------------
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
