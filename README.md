# decision-model-agent-speed

[![check](https://github.com/netsatsawat/decision-model-agent-speed/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/netsatsawat/decision-model-agent-speed/actions/workflows/check.yml)

**Can a small decision model make your AI agent faster? I tested OpenAI's Decisions API and a
local Strands Decider on a small coding agent, 240 runs in all. A plain if-statement beat
both of them. All the raw runs are in this repo, and you can check every number below without
an API key.**

In my last experiment,
[agent-latency-trace](https://github.com/netsatsawat/agent-latency-trace), about 1 model call
in 5 only asked to run the tests. Each of those calls took about 1 s, and its answer is easy
to guess: after an edit, you run the tests. A decision model is a small model that picks the
next step from a short list you give it. OpenAI sells one as the [Decisions
API](https://developers.openai.com/api/docs/guides/decisions), and the Strands Agents project
publishes open ones, such as
[strands-decider-E2B-gemma4-v2-2611](https://huggingface.co/StrandsAgents/strands-decider-E2B-gemma4-v2-2611).
So I wanted to know whether the agent finishes sooner when a decision model makes that call
instead of the agent's model.

![Six real checkout runs on one clock, one per setup. The plain rule finishes first at 8.1 s. The local decision model asked before every step finishes last at 15.5 s.](docs/figures/decision-race.gif)

*One checkout run per setup, on one clock. In each, the model fixed all 3 broken functions in
one edit. Each row is the one-edit run closest to the middle time of all 20 checkout runs for
its setup: runs 16, 2, 12, 13, 9 and 2 in [data/raw/](data/raw/), top to bottom.*

## How the test works

The agent and its 2 tasks come from agent-latency-trace. The agent calls gpt-6.2-sol through
OpenAI's Responses API and has 3 tools: read a file, edit a file and run the tests. Each task
is a small Python module whose tests fail. `checkout` has 3 broken functions and `billing`
has 2. The checkout prompt still says "the bug", as it did in agent-latency-trace. The agent
is done when it replies, and a run passes only if the tests pass at that point. The harness
is our code in [agent.py](agent.py) that runs the agent. It sends each call to the model and
runs the tools the model asks for.

We ran the agent 6 ways, and we call each way an arm.

| arm | what happens |
|---|---|
| `as_is` | The agent as it is. The model picks every step. |
| `rule` | When code changed and the tests have not run since, the harness runs them. No decision model. |
| `api_replace` | At that same point, ask OpenAI's Decisions API (gpt-6-luna) what comes next. |
| `api_front` | Ask the Decisions API before every model call. |
| `local_replace` | As `api_replace`, with the Strands Decider running on a Mac. |
| `local_front` | As `api_front`, with the Strands Decider running on a Mac. |

The decision model picks from the same 4 steps the agent has: `run_tests`, `read_file`,
`edit_file` and `reply`. When its top choice is `run_tests`, the harness runs the tests
itself. It then hands the model a `run_tests` call and its result, the same as if the model
had asked. For any other answer, the model picks the step as usual. After the harness runs
the tests, the next step always goes to the model.

## What we found

On 5 December 2026 we ran 20 rounds. Every run passed. In each round, every arm ran once on
each task, so we have 240 runs in all. The order of the arms turned by one place each round,
so no arm always ran first.

![A plain rule beat both decision models: the median change in task time against the agent as it is, with 95 percent ranges, for 5 setups](docs/figures/dm-results.png)

*Each dot is the median change in task time against the agent as it is, over 40 paired runs.
Left of the black line is faster.*

For the "vs as_is" column, we paired each run with the `as_is` run of the same task and
round. Then we took the median of the 40 differences. A negative number means faster than
`as_is`. Task time and wait per decision are medians. Calls and cost are means per run. The
numbers in brackets are 95 percent bootstrap intervals.

| arm | task time | vs as_is | model calls | decision model calls | wait per decision | cost per run |
|---|---|---|---|---|---|---|
| as_is | 8.45 s | baseline | 4.8 | 0 | n/a | $0.0049 |
| rule | 7.69 s | -0.97 s (-1.32 to -0.74) | 3.75 | 0 | n/a | $0.0052 |
| api_replace | 8.32 s | -0.48 s (-0.69 to 0.03) | 3.75 | 1.75 | 0.38 s | $0.0053 |
| api_front | 9.12 s | +0.60 s (0.21 to 0.89) | 3.6 | 3.6 | 0.34 s | $0.0072 |
| local_replace | 12.78 s | +4.05 s (3.55 to 4.61) | 3.58 | 1.57 | 3.19 s | $0.0052 |
| local_front | 17.02 s | +8.47 s (7.01 to 9.24) | 3.48 | 3.48 | 2.36 s | $0.0069 |

The `rule` runs cost a little more than the `as_is` runs, $0.0052 against $0.0049, even with
1 fewer model call. More of their input missed the prompt cache: 326 tokens per run, against
143 for `as_is`. The front arms cost 40 to 50 percent more than `as_is`. Most of that extra
went to the agent's model, where about 950 input tokens per run missed the cache. The
Decisions API added about $0.0003 per run.

[results/summary.md](results/summary.md) has every interval, the p-values, the token counts
and a table for each task.

**1. A plain rule saved about 1 s per task.** In the `as_is` runs, 40 of the 192 model calls
only asked to run the tests, and those calls took a median of 1.04 s. The `rule` arm runs the
tests itself as soon as code changes, so the model never has to ask. Rule runs made about 1
fewer model call and finished 0.97 s sooner than the paired `as_is` run (Wilcoxon p <
0.0001). The saving showed on both tasks: 0.77 s on `billing` and 1.32 s on `checkout`.

**2. After an edit, both decision models always said "run the tests".** We asked them 256
times while code had changed and the tests had not run since. All 256 answers were
`run_tests`. Hence the replace arms did what the rule does, plus a wait for the answer. Each
API answer took about 0.38 s. With those waits, `api_replace` finished a median of 0.48 s
sooner than `as_is` (p 0.011), about half the rule's saving. Its interval reaches 0.03 s
slower, so the saving may be close to zero. On the `billing` task alone, the saving was 0.07
s, which is no clear difference (p 0.23). On the Mac, the local model took about 3.2 s per
answer, and `local_replace` ended up 4.05 s slower than `as_is`.

**3. Asking before every step made the agent slower.** The front arms asked the decision
model before every model call, about 3.5 times per run. They saved model time like the rule
did. On average, an `api_front` run spent 7.54 s in model calls, about 1.1 s less than an
`as_is` run (8.63 s). However, `api_front` also waited 1.40 s per run for the decision model,
more than the model time it saved. In the paired runs, it finished a median of 0.60 s later
than `as_is`. The local model's waits added up to 9.36 s per run, and `local_front` finished
a median of 8.47 s later.

The front arms also ran the tests too early, once in every run. Right after the agent read
the files, before any code had changed, the decision model chose `run_tests`. The harness ran
them. The task prompt had already told the model that they fail. Here a test run took under
0.1 s, so the early runs added almost nothing to the task time.

**4. The local model got slower as the agent's history grew. The API did not.** A decision
model reads the whole conversation so far, which we call the state. After each step, the
harness adds the model's tool calls and their results to it. The state grows with every step.

![Wait per decision model call against the input tokens it read. The API stays near 0.35 s. The local model on the Mac climbs from about 1.3 s to over 4 s.](docs/figures/dm-wait.png)

*Each dot is one decision model call. The two models count tokens with their own tokenizers,
so the same state has a different count on each.*

On the API, the median wait stayed between 0.34 and 0.36 s at every state size. On the Mac,
the local model's median wait went from 1.30 s under 2,000 tokens to 3.52 s at 3,000 tokens
or more. A longer task has a longer history, so we expect the local wait to keep growing.
[results/summary.md](results/summary.md) has the wait for each band of tokens.

We did not test the local model on an NVIDIA GPU. Its [model
card](https://huggingface.co/StrandsAgents/strands-decider-E2B-gemma4-v2-2611) gives a median
of 62 ms per request on one NVIDIA H100, on a different set of questions. Even at that speed,
a replace arm does what the rule does plus a wait, so it could come close to the rule but not
beat it.

## So what should you do?

If you can write the rule for a step, write the rule. In this agent, the step after an edit
is always the tests, and an if-statement picks it without calling any model. Keep a decision
model for a step that no simple rule can pick. When you do use one, let it replace a model
call instead of putting it in front of every step.

## What this test does not show

- We tested one agent model, 2 small tasks and one day of runs.
- Here the tests ran in milliseconds. If your tests take minutes, an early test run like the
  one in finding 3 will cost you minutes too.
- In this agent, the step after an edit is easy to guess. A decision model may help more on a
  step that a rule cannot pick, such as which agent should handle a user's request. We test
  that step in
  [decision-model-routing](https://github.com/netsatsawat/decision-model-routing).
- We ran the local model only on a Mac, through PyTorch's `mps` device. The [strands-decider
  README](https://github.com/strands-labs/strands-decider) says MLX runs their older v1
  model, strands-decider-2B-qwen3.5-v1-2610, 1.4 to 1.6 times faster than `mps`. It names
  that model as the only v1 model that runs through MLX and does not list MLX for the v2
  model we tested.
- We changed one thing before the full run. Our first plan was to act only when the decision
  model gave `run_tests` a probability of 0.5 or more. In setup step 3 below, on a test state
  with one made-up edit, the local model put `run_tests` on top at 0.496 on all 6 tries. We
  expected that floor to turn the local arms off, so we dropped it. In the full run, 120 of
  the local model's 122 answers after an edit gave `run_tests` 0.5 or more. Before any edit,
  though, the floor would have stopped 19 of the 40 early test runs in `local_front`. We
  changed nothing once the full run began. The note is in [agent.py](agent.py), next to
  `ARMS`.

## What each number means

[analyze.py](analyze.py) works out every number in [results/](results/) from the raw runs in
[data/raw/](data/raw/). [data/README.md](data/README.md) lists every field in a run. Every
run records the commit it ran from (`script_commit`,
[f5c41c2](https://github.com/netsatsawat/decision-model-agent-speed/tree/f5c41c2)). After the
run, we changed agent.py only in its comments, its docstring and its error handling.
deciders.py, the prompts and the tasks are the same as at f5c41c2. We drew the 3 pictures in
[docs/figures/](docs/figures/) from the same raw runs and `results/summary.json`.

- **task time:** seconds from the first step to the agent's reply. It includes the decision
  model calls and every test run.
- **vs as_is:** the median of the paired differences. The interval comes from resampling the
  40 pairs 5,000 times (seed 20261205). The p-value comes from an exact Wilcoxon signed-rank
  test.
- **wait per decision:** the median time of one decision model call, from sending it to the
  answer.
- **cost per run:** worked out from the token counts and OpenAI's list prices on
  5 December 2026. We priced uncached input at the cache-write price. That price is above the
  plain input price, so the estimate may be a little high. We count the local model's calls
  as $0. The whole run cost about $1.39.

## Where each part ran

- The agent's model, gpt-6.2-sol, and the Decisions API, gpt-6-luna, ran on OpenAI's servers.
- The harness, the tests and the local decision model ran on a MacBook Pro (Mac17,2) with an
  Apple M5 chip (10-core CPU, 10-core GPU) and 24 GB of memory, on macOS 26.7.3.
- The local model ran on the Mac's GPU through PyTorch 2.15.0 and its `mps` device, with
  strands-decider 0.4.0, transformers 5.26.0 and Python 3.12.

## Check our numbers, free

You need Python 3.9 or later and nothing outside the standard library.

```bash
make check
```

This runs the tests with stand-ins for the model and the decision models. Then it works out
every number in `results/` again from `data/raw/`, and it fails if any number changed. It
calls no API and loads no model. CI runs the same check on Python 3.9 and 3.14.

## Run it yourself

The run targets call OpenAI's API and cost money. Our 160 runs of the 4 API arms cost about
$0.91, and all 240 runs about $1.39. With `--max-cost 3`, the script starts no new step once
the runs have spent $3.

```bash
export OPENAI_API_KEY=...
make run-api
```

`make run-api` runs `as_is`, `rule`, `api_replace` and `api_front` with Python's standard
library alone. `make run-all` runs all 6 arms. It needs the local model first, see the next
section. Each use writes a new file in `out/runs/`. To see the numbers for that file, pass it
to analyze.py:

```bash
python3 analyze.py out/runs/<file>.jsonl
```

The tests run code that the model wrote. On macOS, agent.py runs them under `sandbox-exec`,
which blocks the network and stops writes outside the run's own folder. On other systems it
stops unless you pass `--no-sandbox`. Pass that only inside a container or a virtual machine
you can delete. Through make, that is `make run-api ARGS=--no-sandbox`.

## Set up the local decision model

The local arms need Python 3.11 or later and a download of about 10 GB. These are the steps
we took, captured from the terminal. [docs/setup/render.py](docs/setup/render.py) turns the
logs in [docs/setup/logs/](docs/setup/logs/) into these pictures, and each picture says which
lines it cut.

**Step 1.** Install the package. The screenshot shows our first install.
[requirements-local.txt](requirements-local.txt) pins every version it pulled in, so install
from that file.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements-local.txt
```

![Step 1: uv creates a Python 3.12 environment and installs strands-decider 0.4.0](docs/setup/1-install.png)

**Step 2.** Download the 10.3 GB model from Hugging Face. Our runs used revision eca68159 of
the model, the snapshot folder in the picture below. If the model card shows a newer
revision, your local numbers may differ.

```bash
.venv/bin/hf download StrandsAgents/strands-decider-E2B-gemma4-v2-2611
```

![Step 2: the Hugging Face CLI downloads the model to its local cache](docs/setup/2-download.png)

**Step 3.** Load the model on the Mac's GPU and ask it one question 6 times. The first of the
6 calls also warms up the model.

```bash
.venv/bin/python docs/setup/local_smoke.py
```

![Step 3: the model loads on mps and picks run_tests at 0.496 on each of 6 calls](docs/setup/3-first-decision.png)

**Step 4.** Before the full run, we did one run of each API arm on both tasks, for $0.054 in
all.

```bash
python3 agent.py --arms as_is rule api_replace api_front --runs 1 --max-cost 0.2 --out out/dryrun-api.jsonl
```

![Step 4: 8 runs, all passed, about $0.054 in all](docs/setup/4-dry-run.png)

**Step 5.** After the full run, delete the model with Hugging Face's own cache command. It
removes the shared files in the cache as well.

```bash
.venv/bin/hf cache rm model/StrandsAgents/strands-decider-E2B-gemma4-v2-2611 --yes
```

![Step 5: the cache command deletes the model and frees 10.3 GB](docs/setup/5-delete.png)

## Files

| path | what it holds |
|---|---|
| [agent.py](agent.py) | the agent, the harness and the 6 arms |
| [deciders.py](deciders.py) | the two decision model clients: OpenAI's Decisions API and the local Strands Decider |
| [analyze.py](analyze.py) | turns the raw runs into `results/` |
| [prompts/](prompts/) | the system prompt and the 2 task prompts |
| [tasks/](tasks/) | the 2 broken modules and their tests |
| [data/raw/](data/raw/) | all 240 runs, one JSON object per line, never edited by hand |
| [results/](results/) | `summary.json` and `summary.md`, made by analyze.py |
| [docs/figures/](docs/figures/) | the race GIF and the 2 charts in this README |
| [docs/setup/](docs/setup/) | the setup logs, their pictures and the smoke test |
| [tests/](tests/) | tests for the harness, the clients and the analysis |

## Credit and license

The agent, its tools and the 2 tasks come from
[agent-latency-trace](https://github.com/netsatsawat/agent-latency-trace), by the same
author. Both repos use the MIT license, see [LICENSE](LICENSE). To cite this repo, use the
details in [CITATION.cff](CITATION.cff).
