"""Checks for agent.py. None of them call an API or load a model. They run anywhere, CI
included. A scripted stand-in plays the model, and another plays the decision model."""
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agent  # noqa: E402

USAGE = {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 900},
         "output_tokens": 40}


def fn(name, call_id, arguments="{}"):
    return {"type": "function_call", "name": name, "call_id": call_id,
            "arguments": arguments}


READS = [fn("read_file", "c1", '{"path": "prices.py"}'),
         fn("read_file", "c2", '{"path": "test_prices.py"}')]
EDIT = [fn("edit_file", "c3", '{"path": "prices.py", "old_text": "x", "new_text": "y"}')]
TESTS = [fn("run_tests", "c4")]
REPLY = [{"type": "message", "role": "assistant",
          "content": [{"type": "output_text", "text": "Fixed it."}]}]


class ScriptedModel:
    """Plays back one list of output items per model call."""

    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.seen = []

    def __call__(self, conn, payload, api_key):
        self.seen.append([dict(i) for i in payload["input"]])
        return {"first_output_s": 0.5, "latency_s": 1.0, "status": "completed",
                "usage": USAGE, "output": self.outputs.pop(0),
                "request_id": "req", "processing_ms": "900"}


class ScriptedDecider:
    name = "api"

    def __init__(self, *choices):
        self.choices = list(choices)
        self.asked = 0

    def decide(self, items):
        self.asked += 1
        choice, p = self.choices.pop(0)
        return {"choice": choice, "probs": {choice: p}, "latency_s": 0.4,
                "cost_usd": 0.0002}


def fake_tool(workdir, name, arguments, sandbox=True):
    return "Edited prices.py." if name == "edit_file" else "ok"


class RunAgentTests(unittest.TestCase):
    def run_arm(self, arm, model, decider=None):
        with mock.patch.object(agent, "stream_call", model), \
                mock.patch.object(agent, "run_tool", fake_tool), \
                mock.patch.object(agent, "run_tests", return_value=(True, "OK")):
            return agent.run_agent("checkout", arm, "key", decider, sandbox=False)

    def test_as_is_lets_the_model_pick_every_step(self):
        run = self.run_arm("as_is", ScriptedModel(READS, EDIT, TESTS, REPLY))
        self.assertEqual(run["model_calls"], 4)
        self.assertEqual(run["harness_tests"], 0)
        self.assertTrue(run["success"])

    def test_rule_runs_the_tests_after_an_edit(self):
        model = ScriptedModel(READS, EDIT, REPLY)
        run = self.run_arm("rule", model)
        self.assertEqual(run["model_calls"], 3)
        self.assertEqual(run["harness_tests"], 1)
        # The model sees the harness's test run as a run_tests call and its result.
        last = model.seen[-1]
        self.assertEqual(last[-2]["name"], "run_tests")
        self.assertEqual(last[-1]["type"], "function_call_output")
        self.assertEqual(last[-2]["call_id"], last[-1]["call_id"])

    def test_replace_asks_only_after_an_edit_and_acts_on_run_tests(self):
        decider = ScriptedDecider(("run_tests", 0.9))
        run = self.run_arm("api_replace", ScriptedModel(READS, EDIT, REPLY), decider)
        self.assertEqual(decider.asked, 1)
        self.assertEqual(run["harness_tests"], 1)
        self.assertEqual(run["model_calls"], 3)
        self.assertTrue(run["decisions"][0]["acted"])
        self.assertTrue(run["decisions"][0]["untested"])

    def test_replace_acts_on_the_top_choice_at_any_probability(self):
        decider = ScriptedDecider(("run_tests", 0.3))
        run = self.run_arm("api_replace", ScriptedModel(READS, EDIT, REPLY), decider)
        self.assertEqual(run["harness_tests"], 1)
        self.assertTrue(run["decisions"][0]["acted"])

    def test_replace_falls_back_to_the_model_on_any_other_choice(self):
        decider = ScriptedDecider(("edit_file", 0.9))
        run = self.run_arm("api_replace", ScriptedModel(READS, EDIT, TESTS, REPLY), decider)
        self.assertEqual(run["harness_tests"], 0)
        self.assertEqual(run["model_calls"], 4)
        self.assertFalse(run["decisions"][0]["acted"])

    def test_front_asks_before_every_model_call_but_never_twice_in_a_row(self):
        decider = ScriptedDecider(("read_file", 0.9), ("run_tests", 0.8), ("reply", 0.7))
        run = self.run_arm("api_front", ScriptedModel(READS, EDIT, REPLY), decider)
        # Asked before the first call, then after the reads (and acted). Not asked right
        # after its own test run, so the model made the edit. Asked again before the reply.
        steps = [d["acted"] for d in run["decisions"]]
        self.assertEqual(steps, [False, True, False])
        self.assertEqual(run["harness_tests"], 1)
        # The second decision fired with no untested change: an early fire.
        self.assertFalse(run["decisions"][1]["untested"])

    def test_a_decider_error_falls_back_to_the_model(self):
        class Broken:
            name = "api"

            def decide(self, items):
                raise agent.deciders.DecisionError("refused")

        run = self.run_arm("api_replace", ScriptedModel(READS, EDIT, TESTS, REPLY), Broken())
        self.assertEqual(run["model_calls"], 4)
        self.assertIn("error", run["decisions"][0])
        self.assertTrue(run["success"])


class PlanTests(unittest.TestCase):
    def test_every_arm_runs_once_per_task_per_round_and_the_order_turns(self):
        plan = agent.plan_runs(3, ["a", "b"], ["x", "y", "z"])
        self.assertEqual(len(plan), 18)
        firsts = [p[2] for p in plan if p[1] == "a"][::3]
        self.assertEqual(firsts, ["x", "y", "z"])

    def test_wants_decision(self):
        self.assertTrue(agent.wants_decision("api_front", False))
        self.assertTrue(agent.wants_decision("local_replace", True))
        self.assertFalse(agent.wants_decision("api_replace", False))
        self.assertFalse(agent.wants_decision("rule", True))


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        (self.dir / "a.py").write_text("x = 1\nx = 1\ny = 2\n")

    def test_edit_needs_old_text_exactly_once(self):
        out = agent.run_tool(self.dir, "edit_file", '{"path":"a.py","old_text":"x = 1",'
                             '"new_text":"x = 3"}', sandbox=False)
        self.assertIn("2 times", out)
        out = agent.run_tool(self.dir, "edit_file", '{"path":"a.py","old_text":"y = 2",'
                             '"new_text":"y = 3"}', sandbox=False)
        self.assertEqual(out, "Edited a.py.")

    def test_paths_outside_the_project_are_refused(self):
        out = agent.run_tool(self.dir, "read_file", '{"path":"../etc/passwd"}', sandbox=False)
        self.assertTrue(out.startswith("Tool error"))

    def test_bad_json_comes_back_as_a_tool_error(self):
        self.assertTrue(
            agent.run_tool(self.dir, "read_file", "{", sandbox=False).startswith("Tool error")
        )


class FakeResponse:
    def __init__(self, status, lines=(), body=b""):
        self.status, self.body = status, body
        self.lines = [ln.encode() for ln in lines]

    def read(self):
        return self.body

    def readline(self):
        return self.lines.pop(0) if self.lines else b""

    def getheader(self, name):
        return {"x-request-id": "req_1", "openai-processing-ms": "812"}.get(name)


class FakeConnection:
    def __init__(self, response):
        self.response = response

    def request(self, method, path, body=None, headers=None):
        self.sent = json.loads(body)

    def getresponse(self):
        return self.response


def sse(*events):
    """Server-sent events as the Responses API streams them: a data line, then a blank."""
    return [line for e in events for line in (f"data: {json.dumps(e)}\n", "\n")]


FINAL = {"type": "response.completed", "response": {
    "status": "completed", "usage": USAGE, "output": TESTS}}


class StreamCallTests(unittest.TestCase):
    def test_reads_the_first_output_and_the_final_response(self):
        added = {"type": "response.output_item.added", "item": {"type": "function_call"}}
        conn = FakeConnection(FakeResponse(200, sse(added, FINAL)))
        call = agent.stream_call(conn, {"model": "m"}, "key")
        self.assertEqual(call["status"], "completed")
        self.assertEqual(call["output"], TESTS)
        self.assertEqual(call["usage"], USAGE)
        self.assertEqual(call["request_id"], "req_1")
        self.assertIsNotNone(call["first_output_s"])
        self.assertGreaterEqual(call["latency_s"], call["first_output_s"])

    def test_a_stream_with_no_final_response_is_an_error(self):
        added = {"type": "response.output_item.added", "item": {"type": "message"}}
        conn = FakeConnection(FakeResponse(200, sse(added)))
        with self.assertRaisesRegex(RuntimeError, "without a final response"):
            agent.stream_call(conn, {"model": "m"}, "key")

    def test_an_http_error_keeps_its_status(self):
        conn = FakeConnection(FakeResponse(401, body=b'{"error": "bad key"}'))
        with self.assertRaises(agent.APIError) as caught:
            agent.stream_call(conn, {"model": "m"}, "key")
        self.assertEqual(caught.exception.status, 401)


class MainTests(unittest.TestCase):
    """main() stops at once on an error that would repeat on every run."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.out = self.dir / "runs.jsonl"

    def main(self, arms, model, decider=None):
        patches = [
            mock.patch.dict(agent.os.environ, {"OPENAI_API_KEY": "key"}),
            mock.patch.object(agent, "stream_call", model),
            mock.patch.object(agent, "run_tool", fake_tool),
            mock.patch.object(agent, "run_tests", return_value=(True, "OK")),
            mock.patch.object(agent.deciders, "OpenAIDecider", return_value=decider),
            mock.patch("sys.stdout", io.StringIO()),
            mock.patch("sys.stderr", io.StringIO()),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return agent.main([
            "--tasks", "checkout", "--arms", *arms, "--runs", "3", "--no-sandbox",
            "--out", str(self.out),
        ])

    def test_a_401_from_the_model_stops_after_the_first_run(self):
        def refused(conn, payload, api_key):
            raise agent.APIError(401, "bad key")

        self.assertEqual(self.main(["as_is"], refused), 1)
        self.assertEqual(len(self.out.read_text().splitlines()), 1)

    def test_a_401_from_the_decision_model_stops_after_the_first_run(self):
        class Refused:
            name = "api"

            def decide(self, items):
                raise agent.deciders.DecisionError("HTTP 401: bad key", 401)

            def close(self):
                pass

        model = ScriptedModel(READS, EDIT, TESTS, REPLY)
        self.assertEqual(self.main(["api_replace"], model, Refused()), 1)
        run = json.loads(self.out.read_text())
        self.assertEqual(run["decisions"][0]["http_status"], 401)
        self.assertTrue(run["success"])   # the model picked the step instead

    def test_the_local_arms_stop_early_without_their_packages(self):
        missing = ImportError("No module named 'strands_decider'")
        with mock.patch.object(agent.deciders, "StrandsDecider", side_effect=missing):
            self.assertEqual(self.main(["local_replace"], ScriptedModel()), 2)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
