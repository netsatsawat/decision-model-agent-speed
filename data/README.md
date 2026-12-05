# The raw runs

`raw/` holds every run of the full experiment, one JSON object per line, exactly as
agent.py wrote them. analyze.py reads them and writes `results/`. We did not edit anything
here by hand.

The runs alternate between the 6 arms and the 2 tasks, and the order of the arms turns by
one place each round (`plan_runs` in agent.py). The agent's model, gpt-6.2-sol, and the
Decisions API ran on OpenAI. The harness and the local decision model ran on a Mac. The
local model used the Mac's GPU through PyTorch's `mps` device.

agent.py saves timings, token counts and the decision models' answers. It does not save
file contents, edits, replies or any other text the model wrote.

## One line, one run

| field | what it holds |
|---|---|
| `task`, `arm`, `run` | which project, which setup, and which round (1 to 20) |
| `stop` | `answered` when the model replied with no tool call. Otherwise `max_calls`, `api_error` or `spending_cap` |
| `success` | the tests passed when the run ended, and the model had replied. The model's own claim does not count |
| `total_s` | seconds from the first step to the reply, decision model calls and test runs included |
| `model_calls`, `decider_calls`, `harness_tests` | how many calls went to the agent's model, how many to the decision model, and how many times the harness ran the tests itself |
| `llm_cost_usd`, `decider_cost_usd`, `cost_usd` | estimated cost from token counts and the prices in `prices_per_mtok` and `decider_prices_per_mtok` |
| `calls` | one entry per model call: its `step`, when it was sent (`sent_s`), how long after sending the first tool call or text started (`first_output_s`) and the call ended (`latency_s`), its token `usage`, the `tool_calls` it asked for, and OpenAI's `request_id` and `processing_ms` |
| `decisions` | one entry per decision model call: its `step`, when it was sent (`sent_s`), how long it took (`latency_s`), its `choice`, every option's probability (`probs`), token counts and cost, whether code had changed since the last test run (`untested`), and whether the harness acted on it (`acted`). An `error` field replaces the answer when the call failed, and the model then picked as usual. Runs from later versions of agent.py also save the failed call's `http_status`. None of the 240 runs here had a failed decision model call |
| `tools` | one entry per tool run: `name`, who asked for it (`by`: `model`, `rule`, `api` or `local`), and its start and end in seconds |
| `act_on` | `top_choice`: the harness ran the tests when the decision model's top choice was run_tests |
| `decider_model` | the decision model the arm used, or null |
| `started_utc`, `python`, `os`, `script_commit` | when the run started, where, and the git commit of agent.py |

`sent_s`, `start_s` and `end_s` are seconds after the run started. `first_output_s` and `latency_s` are seconds after that call was sent. The machine that ran the harness measured all of them.
