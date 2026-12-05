"""Two decision models that pick the agent's next step: OpenAI's Decisions API and a local
Strands Decider.

A decision model answers one multiple-choice question about a state. It returns a choice
and a probability for every option, and it writes no text. Here the state is the agent's
conversation so far, and the question is which tool the agent should use next. agent.py
lets the harness act on the answer only when it needs no arguments: running the tests.

The OpenAI client needs nothing outside the standard library. The Strands client needs
Python 3.11 or later and the packages in requirements-local.txt, and it imports them only
when you build one.
"""
from __future__ import annotations

import http.client
import json
import time

API_HOST, API_PATH = "api.openai.com", "/v1/decisions"
DECISION_MODEL = "gpt-6-luna"
CACHE_KEY = "decision-model-agent-speed-decider"
# US dollars per million input tokens, from OpenAI's pricing page on 2026-12-05. The API
# does not charge for output on this endpoint. For uncached input we use the 30-minute
# cache-write price, which is above the plain input price, so the estimate comes out a
# little high, never low.
DECISION_PRICES = {"input": 0.125, "cached": 0.01}

LOCAL_CHECKPOINT = "StrandsAgents/strands-decider-E2B-gemma4-v2-2611"

QUESTION = (
    "The conversation above is a coding agent at work on a small Python project. "
    "Which step should the agent take next?"
)
CHOICES = {
    "run_tests": "run the project's tests now",
    "read_file": "read a file in the project",
    "edit_file": "change a file in the project",
    "reply": "stop and reply to the developer",
}


def decider_state(items: list) -> list:
    """The agent's conversation as a decision model sees it.

    Reasoning items are left out: they are encrypted, and only the model that wrote them
    can read them. Every other item keeps only the fields a decision model needs.
    """
    state = []
    for it in items:
        kind = it.get("type", "message")
        if kind == "message":
            content = it.get("content")
            if isinstance(content, list):   # a model reply: a list of output_text parts
                content = "".join(p.get("text", "") for p in content)
            state.append({"role": it.get("role", "assistant"), "content": content})
        elif kind == "function_call":
            state.append({
                "type": "function_call", "call_id": it["call_id"], "name": it["name"],
                "arguments": it.get("arguments") or "{}",
            })
        elif kind == "function_call_output":
            state.append({
                "type": "function_call_output", "call_id": it["call_id"],
                "output": it["output"],
            })
    return state


def decision_cost(usage: dict) -> float:
    cached = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
    fresh = usage.get("input_tokens", 0) - cached
    return (fresh * DECISION_PRICES["input"] + cached * DECISION_PRICES["cached"]) / 1e6


class DecisionError(RuntimeError):
    """The decision model gave no usable answer. `status` holds the HTTP status, if any."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class OpenAIDecider:
    """The Decisions API. One connection, reused for every call, as an SDK client would."""

    name = "api"

    def __init__(self, api_key: str, model: str = DECISION_MODEL):
        self.api_key, self.model = api_key, model
        self.conn = http.client.HTTPSConnection(API_HOST, timeout=60)

    def payload(self, items: list) -> dict:
        return {
            "model": self.model, "input": decider_state(items),
            "questions": [{
                "type": "choice", "name": "next", "instructions": QUESTION,
                "choices": [{"value": k, "description": v} for k, v in CHOICES.items()],
            }],
            "prompt_cache_key": CACHE_KEY,
        }

    def decide(self, items: list) -> dict:
        """Ask once. Return the choice, every option's probability, latency and cost."""
        body = json.dumps(self.payload(items)).encode()
        headers = {
            "Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
        }
        t0 = time.perf_counter()
        try:
            self.conn.request("POST", API_PATH, body=body, headers=headers)
            resp = self.conn.getresponse()
            raw = resp.read()
        except (OSError, http.client.HTTPException):
            # A dropped keep-alive connection. Open a new one and try once more.
            self.conn.close()
            self.conn = http.client.HTTPSConnection(API_HOST, timeout=60)
            t0 = time.perf_counter()
            self.conn.request("POST", API_PATH, body=body, headers=headers)
            resp = self.conn.getresponse()
            raw = resp.read()
        latency = time.perf_counter() - t0
        if resp.status != 200:
            raise DecisionError(
                f"HTTP {resp.status}: {raw[:300].decode('utf-8', 'replace')}", resp.status
            )
        data = json.loads(raw)
        answer = next(
            (a for a in data.get("answers", []) if a.get("name") == "next"), None
        )
        if not answer or answer.get("type") != "choice":
            # A refusal, or an answer of a kind we did not ask for.
            raise DecisionError(f"no choice in the answer: {str(answer)[:300]}")
        usage = data.get("usage") or {}
        return {
            "choice": answer["choice"],
            "probs": {p["value"]: p["probability"] for p in answer["probabilities"]},
            "latency_s": round(latency, 4),
            "processing_ms": resp.getheader("openai-processing-ms"),
            "input_tokens": usage.get("input_tokens"),
            "cached_tokens": (usage.get("input_tokens_details") or {}).get("cached_tokens"),
            "cost_usd": round(decision_cost(usage), 7),
        }

    def close(self) -> None:
        self.conn.close()


class StrandsDecider:
    """A Strands Decider running on this machine. Loading it takes a while, so build one
    per batch of runs, not one per run."""

    name = "local"

    def __init__(self, checkpoint: str = LOCAL_CHECKPOINT, device: str = "mps"):
        from strands_decider.core import Request   # noqa: F401, checked here, used below
        from strands_decider.decision import load_decision_engine

        self.checkpoint, self.device = checkpoint, device
        t0 = time.perf_counter()
        self.engine = load_decision_engine(checkpoint, device=device)
        self.load_s = round(time.perf_counter() - t0, 2)

    def request(self, items: list):
        from strands_decider.core import Request

        return Request.model_validate({
            "state": decider_state(items),
            "questions": {
                "next": {"type": "choice", "instructions": QUESTION, "criteria": CHOICES},
            },
        })

    def decide(self, items: list) -> dict:
        req = self.request(items)
        t0 = time.perf_counter()
        out = self.engine.evaluate(req)
        latency = time.perf_counter() - t0
        dumped = out.model_dump(exclude_none=True)
        answer = dumped["answers"]["next"]
        if "choice" not in answer:
            raise DecisionError(f"no choice in the answer: {str(answer)[:300]}")
        return {
            "choice": answer["choice"], "probs": dict(answer["probabilities"]),
            "latency_s": round(latency, 4),
            "input_tokens": (dumped.get("usage") or {}).get("input_tokens"),
            "cost_usd": 0.0,
        }

    def close(self) -> None:
        pass
