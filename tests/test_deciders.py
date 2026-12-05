"""Checks for deciders.py. None of them call the API or load a model."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import deciders  # noqa: E402

ITEMS = [
    {"role": "developer", "content": "You are a coding agent."},
    {"role": "user", "content": "Fix prices.py."},
    {"type": "reasoning", "id": "rs_1", "encrypted_content": "gAAAA..."},
    {"type": "function_call", "id": "fc_1", "status": "completed", "call_id": "c1",
     "name": "edit_file", "arguments": "{}"},
    {"type": "function_call_output", "call_id": "c1", "output": "Edited prices.py."},
    {"type": "message", "role": "assistant", "id": "msg_1",
     "content": [{"type": "output_text", "text": "Done. "}, {"type": "output_text",
                                                             "text": "All pass."}]},
]

ANSWER = {
    "model": "gpt-6-luna",
    "answers": [{
        "type": "choice", "name": "next", "choice": "run_tests", "confidence": 0.9,
        "probabilities": [{"value": "run_tests", "probability": 0.95},
                          {"value": "reply", "probability": 0.05}],
    }],
    "usage": {"input_tokens": 2000, "input_tokens_details": {"cached_tokens": 1500},
              "output_tokens": 0},
}


class FakeResponse:
    def __init__(self, status, body):
        self.status, self.body = status, body

    def read(self):
        return self.body

    def getheader(self, name):
        return "140" if name == "openai-processing-ms" else None


class FakeConn:
    def __init__(self, status=200, body=ANSWER):
        self.status, self.body, self.sent = status, json.dumps(body).encode(), []

    def request(self, method, path, body=None, headers=None):
        self.sent.append((method, path, json.loads(body), headers))

    def getresponse(self):
        return FakeResponse(self.status, self.body)

    def close(self):
        pass


class StateTests(unittest.TestCase):
    def test_reasoning_is_dropped_and_items_keep_only_what_a_decider_needs(self):
        state = deciders.decider_state(ITEMS)
        self.assertEqual(len(state), 5)
        self.assertNotIn("reasoning", [s.get("type") for s in state])
        self.assertEqual(state[2], {"type": "function_call", "call_id": "c1",
                                    "name": "edit_file", "arguments": "{}"})
        self.assertEqual(state[4], {"role": "assistant", "content": "Done. All pass."})

    def test_cost_uses_the_cached_price_for_cached_tokens(self):
        cost = deciders.decision_cost(ANSWER["usage"])
        self.assertAlmostEqual(cost, (500 * 0.125 + 1500 * 0.01) / 1e6)


class OpenAIDeciderTests(unittest.TestCase):
    def make(self, conn):
        d = deciders.OpenAIDecider("key")
        d.conn = conn
        return d

    def test_request_shape(self):
        conn = FakeConn()
        self.make(conn).decide(ITEMS)
        method, path, body, headers = conn.sent[0]
        self.assertEqual((method, path), ("POST", "/v1/decisions"))
        self.assertEqual(body["model"], "gpt-6-luna")
        q = body["questions"][0]
        self.assertEqual((q["type"], q["name"]), ("choice", "next"))
        self.assertEqual([c["value"] for c in q["choices"]], list(deciders.CHOICES))
        self.assertEqual(headers["Authorization"], "Bearer key")

    def test_answer_is_parsed(self):
        out = self.make(FakeConn()).decide(ITEMS)
        self.assertEqual(out["choice"], "run_tests")
        self.assertEqual(out["probs"], {"run_tests": 0.95, "reply": 0.05})
        self.assertEqual((out["input_tokens"], out["cached_tokens"]), (2000, 1500))
        self.assertEqual(out["processing_ms"], "140")

    def test_http_error_raises_with_its_status(self):
        with self.assertRaises(deciders.DecisionError) as ctx:
            self.make(FakeConn(status=429, body={"error": "slow down"})).decide(ITEMS)
        self.assertEqual(ctx.exception.status, 429)

    def test_a_refusal_raises(self):
        refusal = dict(ANSWER, answers=[{"type": "refusal", "name": "next"}])
        with self.assertRaises(deciders.DecisionError):
            self.make(FakeConn(body=refusal)).decide(ITEMS)


class LocalDeciderTests(unittest.TestCase):
    def test_importing_deciders_does_not_import_the_local_model_packages(self):
        self.assertNotIn("strands_decider", sys.modules)
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
