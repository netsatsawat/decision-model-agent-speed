"""Does a decision model make a coding agent faster? Run the same agent six ways and time it.

The agent and its two small tasks come from agent-latency-trace
(https://github.com/netsatsawat/agent-latency-trace), by the same author under the same
MIT license. The agent reads files, edits them and runs the tests, one model call at a
time, on OpenAI's Responses API. In those runs, about 1 call in 5 did nothing but ask to
run the tests. That call needs no arguments, so a cheaper picker could make it instead.

The six setups ("arms"):

  as_is          The agent as it is. The model picks every step.
  rule           A fixed rule: when code changed and the tests have not run since, the
                 harness runs them and hands the model the result. No decision model.
  api_replace    When code changed and the tests have not run since, ask OpenAI's
                 Decisions API what comes next. If its top choice is run_tests, the
                 harness runs them. Otherwise the model picks as usual.
  api_front      Ask the Decisions API before every model call, with the same rule for
                 acting on the answer.
  local_replace  As api_replace, with a Strands Decider on this machine.
  local_front    As api_front, with a Strands Decider on this machine.

When the harness runs the tests, the model sees a run_tests call and its result, the same
as if it had asked. It never sees two harness steps in a row.

    export OPENAI_API_KEY=...
    python3 agent.py --arms as_is rule api_replace api_front --runs 20 --max-cost 3
    .venv/bin/python agent.py --runs 20 --max-cost 3      # all 6, with the local model

The API arms need Python 3.9 or later and nothing outside the standard library. The local
arms need the packages in requirements-local.txt and a download of about 10 GB.

The tests run code the model wrote. On macOS they run under sandbox-exec, which blocks
the network and stops writes outside the run's own folder. On other systems the script
stops unless you pass --no-sandbox. Pass it only inside a container or a virtual machine
you can delete. The tests get only PATH, HOME, LANG and TMPDIR from the environment.

Every run is one line in out/runs/<date>-<time>.jsonl, with the date and time in UTC.
Each use of the script writes a new file there, and git ignores out/. Our runs are in
data/raw/, and analyze.py turns them into the numbers in results/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import deciders

ROOT = Path(__file__).resolve().parent
API_HOST, API_PATH = "api.openai.com", "/v1/responses"
CACHE_KEY = "decision-model-agent-speed"
# According to OpenAI's error-codes guide, a retry does not fix these 429 errors.
BILLING_429 = (
    "insufficient_quota", "credit_balance_exhausted",
    "organization_spend_limit_exceeded", "project_spend_limit_exceeded",
    "api_key_spend_limit_exceeded", "organization_usage_limit_exceeded",
)
# A run that needs more model calls than this stops and counts as failed.
MAX_CALLS = 10
TEST_TIMEOUT_S = 60
ARMS = ("as_is", "rule", "api_replace", "api_front", "local_replace", "local_front")
# The harness acts on the decision model's own answer: its top choice, at any probability.
# We first planned to act only at 0.5 or more. Before the full run, on a test state with
# one made-up edit, the local model put run_tests on top at 0.496 on all 6 tries. We
# expected the floor to turn the local arms off, so we dropped it. We changed nothing after
# the full run began. In the full run, 120 of the local model's 122 answers after an edit
# gave run_tests 0.5 or more. Before any edit, the floor would have stopped 19 of
# local_front's 40 early test runs.

# gpt-6.2-sol's prices in US dollars per million tokens, from OpenAI's pricing page on
# 2026-12-05. For uncached input we use the 30-minute cache-write price of $2.50, which is
# above the $2.00 input price, so the cost estimate comes out a little high, never low.
DEFAULT_MODEL = "gpt-6.2-sol"
PRICES = {"input": 2.50, "cached": 0.10, "output": 10.00}

FILE_NAME = {"type": "string", "description": "A file name, such as prices.py."}
TOOLS = [
    {
        "type": "function", "name": "read_file", "strict": True,
        "description": "Return the full text of one file in the project folder.",
        "parameters": {
            "type": "object", "additionalProperties": False, "required": ["path"],
            "properties": {"path": FILE_NAME},
        },
    },
    {
        "type": "function", "name": "edit_file", "strict": True,
        "description": "Replace one exact piece of text in a file with new text.",
        "parameters": {
            "type": "object", "additionalProperties": False,
            "required": ["path", "old_text", "new_text"],
            "properties": {
                "path": FILE_NAME,
                "old_text": {
                    "type": "string",
                    "description": "Text that appears exactly once in the file.",
                },
                "new_text": {
                    "type": "string", "description": "The text to put in its place.",
                },
            },
        },
    },
    {
        "type": "function", "name": "run_tests", "strict": True,
        "description": (
            "Run every unittest test in the project and return what the runner printed."
        ),
        "parameters": {
            "type": "object", "additionalProperties": False, "required": [],
            "properties": {},
        },
    },
]


# ---------------------------------------------------------------- tools

def _inside(workdir: Path, name: str) -> Path:
    path = (workdir / name).resolve()
    if path.parent != workdir.resolve():
        raise ValueError(f"{name} is not a file in the project folder")
    return path


def run_tests(workdir: Path, sandbox: bool = True) -> tuple[bool, str]:
    """Run the project's tests. Return whether they passed and the last lines printed."""
    cmd = [sys.executable, "-B", "-m", "unittest", "-q"]
    if sandbox:
        # No network, and no writes anywhere except this run's folder and the null device.
        profile = (
            "(version 1)(allow default)(deny network*)(deny file-write*)"
            f'(allow file-write* (subpath "{workdir.resolve()}") (literal "/dev/null"))'
        )
        cmd = ["sandbox-exec", "-p", profile] + cmd
    # The tests run code the model wrote, and their output goes back to the model. We pass
    # them only these 4 variables, so they cannot see a key or token in the environment.
    env = {
        k: os.environ[k] for k in ("PATH", "HOME", "LANG", "TMPDIR") if k in os.environ
    }
    try:
        done = subprocess.run(
            cmd, cwd=workdir, env=env, capture_output=True, text=True,
            timeout=TEST_TIMEOUT_S
        )
    except subprocess.TimeoutExpired:
        return False, f"The tests did not finish within {TEST_TIMEOUT_S} seconds."
    text = (done.stdout + done.stderr).strip()
    return done.returncode == 0, "\n".join(text.splitlines()[-30:])


def run_tool(workdir: Path, name: str, arguments: str, sandbox: bool = True) -> str:
    """Run one tool call and return its result as text, errors included."""
    try:
        args = json.loads(arguments)
        if name == "read_file":
            return _inside(workdir, args["path"]).read_text()
        if name == "edit_file":
            path = _inside(workdir, args["path"])
            text = path.read_text()
            count = text.count(args["old_text"])
            if count != 1:
                return (
                    f"Edit failed: the old text appears {count} times in {args['path']}, "
                    "not once."
                )
            path.write_text(text.replace(args["old_text"], args["new_text"]))
            return f"Edited {args['path']}."
        if name == "run_tests":
            return run_tests(workdir, sandbox)[1]
        return f"There is no tool called {name}."
    except (OSError, ValueError, KeyError, TypeError) as err:
        return f"Tool error: {err}"


# ---------------------------------------------------------------- one model call

class APIError(RuntimeError):
    """The API answered with an HTTP error. `status` holds the HTTP status code."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status


def stream_call(conn: http.client.HTTPSConnection, payload: dict, api_key: str) -> dict:
    """Send one streamed request. Return when the first output item and the end arrived,
    the output items, token usage and 2 response headers. Times are seconds after the
    request was sent."""
    body = json.dumps(payload).encode()
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    first_output, final = None, None
    t0 = time.perf_counter()
    conn.request("POST", API_PATH, body=body, headers=headers)
    resp = conn.getresponse()
    if resp.status != 200:
        detail = resp.read()[:500].decode("utf-8", "replace")
        raise APIError(resp.status, detail)
    ids = {
        "request_id": resp.getheader("x-request-id"),
        "processing_ms": resp.getheader("openai-processing-ms"),
    }
    data_lines = []
    while True:
        raw = resp.readline()
        if not raw:   # the stream has ended and the connection is free for the next call
            break
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            data_lines.append(line[5:].strip())
            continue
        if line or not data_lines:
            continue
        msg = json.loads("\n".join(data_lines))
        data_lines = []
        kind = msg.get("type", "")
        item_type = (msg.get("item") or {}).get("type", "")
        if (
            first_output is None and kind == "response.output_item.added"
            and item_type in ("function_call", "message")
        ):
            first_output = round(time.perf_counter() - t0, 4)
        if kind in ("response.completed", "response.failed", "response.incomplete"):
            final = msg["response"]
        if kind == "error":
            raise RuntimeError(f"stream error: {msg}")
    if final is None:
        raise RuntimeError("the stream ended without a final response")
    return {
        "first_output_s": first_output, "latency_s": round(time.perf_counter() - t0, 4),
        "status": final.get("status"), "usage": final.get("usage") or {},
        "output": final.get("output") or [], **ids,
    }


def call_cost(usage: dict, prices: dict) -> float:
    cached = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
    fresh = usage.get("input_tokens", 0) - cached
    return (
        fresh * prices["input"] + cached * prices["cached"]
        + usage.get("output_tokens", 0) * prices["output"]
    ) / 1e6


def script_commit() -> str | None:
    """The short hash of the git commit this script runs from, or None outside git."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
            text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return (done.stdout.strip() or None) if done.returncode == 0 else None


# ---------------------------------------------------------------- the harness step

def harness_tests(items: list, workdir: Path, sandbox: bool, n: int) -> str:
    """Run the tests for the model and add the call and its result to the conversation,
    shaped as if the model had asked for them."""
    result = run_tests(workdir, sandbox)[1]
    call_id = f"call_harness_{n}"
    items.append({
        "type": "function_call", "call_id": call_id, "name": "run_tests",
        "arguments": "{}",
    })
    items.append({"type": "function_call_output", "call_id": call_id, "output": result})
    return result


def wants_decision(arm: str, untested: bool) -> bool:
    """Whether this arm asks its decision model before the next model call."""
    if arm.endswith("_front"):
        return True
    return arm.endswith("_replace") and untested


# ---------------------------------------------------------------- one agent run

def run_agent(
    task_name: str, arm: str, api_key: str, decider=None, spend_left: float = 1.0,
    sandbox: bool = True, model: str = DEFAULT_MODEL, prices: dict = PRICES,
) -> dict:
    """Run the agent once on a fresh copy of the task and return what was timed."""
    system = (ROOT / "prompts" / "system.md").read_text()
    task = (ROOT / "prompts" / f"task-{task_name}.md").read_text()
    workdir = Path(tempfile.mkdtemp(prefix="decision-model-"))
    for f in (ROOT / "tasks" / task_name).glob("*.py"):
        shutil.copy(f, workdir / f.name)

    # The system prompt goes first in the input, as a developer message, so the cache
    # covers it (OpenAI's prompt caching guide, read 2026-11-26).
    items = [{"role": "developer", "content": system}, {"role": "user", "content": task}]
    calls, decisions, tools = [], [], []
    llm_cost = decider_cost = 0.0
    stop = "max_calls"
    untested = False        # code changed and the tests have not run since
    last_harness = False    # the step before this one was the harness's
    conn = http.client.HTTPSConnection(API_HOST, timeout=600)
    t_run = time.perf_counter()
    step = 0
    while len(calls) < MAX_CALLS:
        step += 1
        if llm_cost + decider_cost > spend_left:
            stop = "spending_cap"
            break

        act, by = False, None
        if not last_harness:
            if arm == "rule" and untested:
                act, by = True, "rule"
            elif decider is not None and wants_decision(arm, untested):
                sent = time.perf_counter() - t_run
                try:
                    d = decider.decide(items)
                except (
                    deciders.DecisionError, OSError, http.client.HTTPException,
                    ValueError, KeyError,
                ) as e:
                    # The model picks this step instead. The error stays in the log.
                    d = {"error": str(e)[:300], "http_status": getattr(e, "status", None)}
                d.update({"step": step, "sent_s": round(sent, 4), "untested": untested})
                act = d.get("choice") == "run_tests"
                d["acted"] = act
                decisions.append(d)
                decider_cost += d.get("cost_usd", 0.0)
                by = decider.name
        if act:
            start = time.perf_counter() - t_run
            harness_tests(items, workdir, sandbox, step)
            tools.append({
                "step": step, "name": "run_tests", "by": by,
                "start_s": round(start, 4),
                "end_s": round(time.perf_counter() - t_run, 4),
            })
            untested, last_harness = False, True
            continue
        last_harness = False

        payload = {
            "model": model, "input": items, "tools": TOOLS, "prompt_cache_key": CACHE_KEY,
            "reasoning": {"effort": "medium"}, "parallel_tool_calls": True,
            "store": False, "include": ["reasoning.encrypted_content"], "stream": True,
        }
        sent = time.perf_counter() - t_run
        try:
            call = stream_call(conn, payload, api_key)
        except (OSError, http.client.HTTPException, RuntimeError, ValueError) as err:
            calls.append({
                "step": step, "sent_s": round(sent, 4), "error": str(err)[:500],
                "http_status": getattr(err, "status", None),
            })
            stop = "api_error"
            break
        llm_cost += call_cost(call["usage"], prices)
        output = call.pop("output")
        fn_calls = [o for o in output if o.get("type") == "function_call"]
        call.update({
            "step": step, "sent_s": round(sent, 4),
            "output_types": [o.get("type") for o in output],
            "tool_calls": [o.get("name") for o in fn_calls],
        })
        calls.append(call)
        items.extend(output)
        if call["status"] != "completed":
            stop = "api_error"
            break
        if not fn_calls:
            stop = "answered"
            break

        # The tool calls run one at a time, in the order the model asked for them.
        for fc in fn_calls:
            start = time.perf_counter() - t_run
            result = run_tool(workdir, fc["name"], fc.get("arguments") or "{}", sandbox)
            tools.append({
                "step": step, "name": fc["name"], "by": "model",
                "start_s": round(start, 4),
                "end_s": round(time.perf_counter() - t_run, 4),
            })
            if fc["name"] == "edit_file" and result.startswith("Edited "):
                untested = True
            if fc["name"] == "run_tests":
                untested = False
            items.append({
                "type": "function_call_output", "call_id": fc["call_id"],
                "output": result,
            })

    total = round(time.perf_counter() - t_run, 4)
    conn.close()
    # Run the tests again to decide success. The model's reply does not count.
    passed, _ = run_tests(workdir, sandbox)
    shutil.rmtree(workdir, ignore_errors=True)
    return {
        "task": task_name, "arm": arm, "model": model, "stop": stop,
        "success": passed and stop == "answered", "total_s": total,
        "model_calls": len(calls), "decider_calls": len(decisions),
        "harness_tests": sum(1 for t in tools if t["by"] != "model"),
        "llm_cost_usd": round(llm_cost, 6), "decider_cost_usd": round(decider_cost, 7),
        "cost_usd": round(llm_cost + decider_cost, 6),
        "calls": calls, "decisions": decisions, "tools": tools,
    }


# ---------------------------------------------------------------- main

def plan_runs(runs: int, tasks: list, arms: list) -> list:
    """Every arm once per task per round. The arm order turns by one place each round,
    so no arm always runs first, when the caches are coldest."""
    plan = []
    for i in range(1, runs + 1):
        turn = (i - 1) % len(arms)
        order = arms[turn:] + arms[:turn]
        plan += [(i, task, arm) for task in tasks for arm in order]
    return plan


def main(argv=None) -> int:
    tasks = sorted(p.name for p in (ROOT / "tasks").iterdir() if p.is_dir())
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="example:\n  python3 agent.py --arms as_is rule api_replace api_front "
        "--runs 20 --max-cost 3",
    )
    ap.add_argument(
        "--tasks", nargs="+", default=tasks, choices=tasks,
        help="the projects in tasks/ that the agent fixes (default: all)"
    )
    ap.add_argument(
        "--arms", nargs="+", default=list(ARMS), choices=ARMS,
        help="the setups to compare (default: all 6)"
    )
    ap.add_argument("--runs", type=int, default=20, help="runs per arm per task (default 20)")
    ap.add_argument(
        "--max-cost", type=float, default=3.0,
        help="spending cap in US dollars for all the runs together (default: 3)"
    )
    ap.add_argument(
        "--device", default="mps", choices=["mps", "cuda", "cpu"],
        help="where the local decision model runs (default: mps)"
    )
    ap.add_argument("--out", type=Path, default=None, help="JSONL file to append runs to")
    ap.add_argument(
        "--no-sandbox", action="store_true",
        help="run the tests without sandbox-exec. Use it only inside a container or "
        "virtual machine you can delete"
    )
    args = ap.parse_args(argv)
    if args.runs < 1:
        ap.error("--runs must be 1 or more")
    if args.max_cost <= 0:
        ap.error("--max-cost must be above 0")
    if not shutil.which("sandbox-exec") and not args.no_sandbox:
        print(
            "sandbox-exec is not on this system. Run the script inside a container or "
            "virtual machine you can delete, and pass --no-sandbox.", file=sys.stderr
        )
        return 2
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Set OPENAI_API_KEY first.", file=sys.stderr)
        return 2

    found = {}
    if any(a.startswith("api_") for a in args.arms):
        found["api"] = deciders.OpenAIDecider(api_key)
    if any(a.startswith("local_") for a in args.arms):
        print(f"Loading {deciders.LOCAL_CHECKPOINT} on {args.device} ...", flush=True)
        try:
            local = deciders.StrandsDecider(device=args.device)
        except ImportError as e:
            print(
                f"The local arms need the packages in requirements-local.txt ({e}). "
                "See the README, or run the API arms alone with "
                "--arms as_is rule api_replace api_front.", file=sys.stderr
            )
            return 2
        # The first calls build kernels and fill caches. Do them before the clock matters.
        warm = [{"role": "user", "content": "Fix the failing test in prices.py."}]
        for _ in range(3):
            local.decide(warm)
        print(f"Loaded in {local.load_s} s.", flush=True)
        found["local"] = local

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d-%H%M%S")
    out = args.out or ROOT / "out" / "runs" / f"{stamp}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    commit = script_commit()
    spent = 0.0
    for i, task, arm in plan_runs(args.runs, args.tasks, args.arms):
        if spent >= args.max_cost:
            print(f"Stopped at the spending cap of ${args.max_cost:.2f}.")
            break
        decider = found.get(arm.split("_")[0])   # "api", "local", or None
        started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        run = run_agent(
            task, arm, api_key, decider, args.max_cost - spent, not args.no_sandbox
        )
        spent += run["cost_usd"]
        run.update({
            "run": i, "started_utc": started, "prices_per_mtok": PRICES,
            "decider_prices_per_mtok": deciders.DECISION_PRICES, "act_on": "top_choice",
            "decider_model": (
                deciders.DECISION_MODEL if arm.startswith("api_")
                else deciders.LOCAL_CHECKPOINT if arm.startswith("local_") else None
            ),
            "python": platform.python_version(), "os": platform.system(),
            "script_commit": commit,
        })
        with out.open("a") as fh:
            fh.write(json.dumps(run) + "\n")
        print(
            f"run {i:>2} {task:<8} {arm:<13} {run['stop']:<10} ok={run['success']!s:<5} "
            f"calls={run['model_calls']} dec={run['decider_calls']} "
            f"ht={run['harness_tests']} {run['total_s']:6.2f} s  ${run['cost_usd']:.4f}"
            f"  (total ${spent:.3f})", flush=True
        )
        failed = [d for d in run["decisions"] if "error" in d]
        if failed:
            print(
                f"  {len(failed)} of {len(run['decisions'])} decision model calls failed. "
                "The model picked those steps. " + failed[-1]["error"][:200],
                file=sys.stderr
            )
            if any(d.get("http_status") in (400, 401, 403, 404) for d in failed):
                print(
                    "This error would repeat on every run. The script stops here. "
                    f"Wrote {out}.", file=sys.stderr
                )
                return 1
        if run["stop"] == "api_error":
            last = run["calls"][-1]
            reason = last.get("error", f"The response ended as {last.get('status')}.")
            print("  " + reason[:300], file=sys.stderr)
            no_credit = (
                last.get("http_status") == 429 and any(c in reason for c in BILLING_429)
            )
            if last.get("http_status") in (400, 401, 403, 404) or no_credit:
                print(
                    "This error would repeat on every run. The script stops here. "
                    f"Wrote {out}.", file=sys.stderr
                )
                return 1
    for d in found.values():
        d.close()
    print(f"Wrote {out}. Spent about ${spent:.3f}.")
    print(f"To see the numbers for these runs alone: python3 analyze.py {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
