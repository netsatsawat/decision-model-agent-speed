"""Turn the raw runs in data/raw/ into the numbers in results/.

    python3 analyze.py             # reads every file in data/raw/, writes results/
    python3 analyze.py FILE [...]  # reads only these run files, writes out/<first file>/
    python3 analyze.py --check     # fails if results/ no longer matches the raw runs

Every number in results/ comes from this file, so anyone can check them from the raw
logs without calling the API again. It needs Python 3.9 or later and nothing else.

What it reports, for each task and each arm (see agent.py for the arms):

  pass rate      Runs whose tests passed after the agent stopped, with a 95 percent
                 Wilson interval.
  task time      Median seconds from the first call to the agent's reply, with a 95
                 percent bootstrap interval.
  vs as_is       Each run is paired with the as_is run of the same task and round. The
                 median of those paired differences, its bootstrap interval, and a
                 two-sided Wilcoxon signed-rank test (exact, with ties).
  decider wait   Median seconds per decision model call.
  time per run   Mean seconds per run spent in model calls, and waiting for the
                 decision model.
  uncached input Mean input tokens per run that the prompt cache did not cover.
  early fires    Times the harness ran the tests on a decision model's word while no
                 code had changed since the last test run.

It also reports the model call the decision model is meant to replace: as_is calls whose
only output was a run_tests call.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
ARMS = ("as_is", "rule", "api_replace", "api_front", "local_replace", "local_front")
# The bootstrap uses a fixed seed, so --check reproduces the same intervals.
SEED = 20261205
RESAMPLES = 5000


# ---------------------------------------------------------------- statistics

def median_ci(values: list, rng: random.Random) -> dict:
    """Median with a 95 percent bootstrap interval."""
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0, "median": None, "lo": None, "hi": None}
    meds = sorted(
        statistics.median(rng.choices(values, k=len(values))) for _ in range(RESAMPLES)
    )
    return {
        "n": len(values), "median": round(statistics.median(values), 3),
        "lo": round(meds[int(0.025 * RESAMPLES)], 3),
        "hi": round(meds[int(0.975 * RESAMPLES) - 1], 3),
    }


def wilson(k: int, n: int, z: float = 1.959964) -> dict:
    """A pass rate with its 95 percent Wilson interval."""
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "lo": None, "hi": None}
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {
        "k": k, "n": n, "rate": round(p, 3),
        "lo": round(max(0.0, centre - half), 3), "hi": round(min(1.0, centre + half), 3),
    }


def wilcoxon(diffs: list) -> dict:
    """Two-sided exact Wilcoxon signed-rank test. Zero differences are dropped, tied
    absolute differences share their mean rank, and the exact null distribution is
    counted over those ranks."""
    d = [x for x in diffs if x != 0]
    n = len(d)
    if n == 0:
        return {"n": 0, "w_plus": None, "p": None}
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks2 = [0] * n            # twice each rank, so tied ranks stay whole numbers
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks2[order[k]] = i + j + 2   # twice the mean of ranks i+1 .. j+1
        i = j + 1
    w2 = sum(r for r, x in zip(ranks2, d) if x > 0)
    # How many of the 2^n sign patterns give each rank sum.
    counts = {0: 1}
    for r in ranks2:
        nxt = dict(counts)
        for s, c in counts.items():
            nxt[s + r] = nxt.get(s + r, 0) + c
        counts = nxt
    total = 2 ** n
    lower = sum(c for s, c in counts.items() if s <= w2) / total
    upper = sum(c for s, c in counts.items() if s >= w2) / total
    p = min(1.0, 2 * min(lower, upper))
    return {"n": n, "w_plus": w2 / 2, "p": float(f"{p:.3g}")}


# ---------------------------------------------------------------- loading

def display_path(f: Path) -> str:
    try:
        return str(f.resolve().relative_to(ROOT))
    except ValueError:
        return f.name


def load_runs(raw_files: list) -> list:
    runs = []
    for f in raw_files:
        for line_no, line in enumerate(f.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                runs.append(json.loads(line))
            except json.JSONDecodeError as err:
                raise SystemExit(f"{display_path(f)} line {line_no}: {err}")
    if not runs:
        raise SystemExit("No runs found.")
    models = {r["model"] for r in runs}
    if len(models) > 1:
        raise SystemExit(f"The runs mix models: {sorted(models)}. Pass one model's files.")
    return runs


# ---------------------------------------------------------------- summary

def pick_calls(runs: list) -> list:
    """Latency of as_is model calls whose only output was a run_tests call: the call a
    decision model is meant to replace."""
    return [
        c["latency_s"] for r in runs if r["arm"] == "as_is" for c in r["calls"]
        if c.get("tool_calls") == ["run_tests"] and c.get("latency_s") is not None
    ]


# Bands of decision model input tokens. The two decision models count tokens with their own
# tokenizers, so the same state has a different count on each.
TOKEN_BANDS = ((0, 2000), (2000, 2500), (2500, 3000), (3000, None))


def wait_by_size(runs: list, kind: str, rng: random.Random) -> list:
    """Median seconds per decision model call, by how many input tokens it read."""
    ds = [d for r in runs if r["arm"].startswith(kind + "_") for d in r["decisions"]
          if d.get("input_tokens") is not None]
    out = []
    for lo, hi in TOKEN_BANDS:
        waits = [d["latency_s"] for d in ds
                 if d["input_tokens"] >= lo and (hi is None or d["input_tokens"] < hi)]
        if waits:
            out.append({"from_tokens": lo, "to_tokens": hi, **median_ci(waits, rng)})
    return out


def uncached_input(call: dict) -> int:
    """Input tokens of one model call that the prompt cache did not cover."""
    usage = call.get("usage") or {}
    cached = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
    return usage.get("input_tokens", 0) - cached


def arm_summary(rs: list, base: dict, rng: random.Random) -> dict:
    decisions = [d for r in rs for d in r["decisions"]]
    waits = [d["latency_s"] for d in decisions if "latency_s" in d]
    paired = [
        r["total_s"] - base[(r["task"], r["run"])]["total_s"]
        for r in rs if (r["task"], r["run"]) in base
    ]
    return {
        "runs": len(rs),
        "pass": wilson(sum(1 for r in rs if r["success"]), len(rs)),
        "task_s": median_ci([r["total_s"] for r in rs], rng),
        "model_calls": statistics.median([r["model_calls"] for r in rs]),
        "model_calls_mean": round(statistics.mean([r["model_calls"] for r in rs]), 2),
        "model_s_per_run": round(statistics.mean(
            [sum(c.get("latency_s", 0.0) for c in r["calls"]) for r in rs]
        ), 2),
        "decider_wait_s_per_run": round(statistics.mean(
            [sum(d.get("latency_s", 0.0) for d in r["decisions"]) for r in rs]
        ), 2),
        "model_input_tokens_per_run": round(statistics.mean(
            [sum((c.get("usage") or {}).get("input_tokens", 0) for c in r["calls"]) for r in rs]
        )),
        "model_uncached_input_tokens_per_run": round(statistics.mean(
            [sum(uncached_input(c) for c in r["calls"]) for r in rs]
        )),
        "cost_per_run_usd": round(statistics.mean([r["cost_usd"] for r in rs]), 5),
        "decider_cost_per_run_usd": round(
            statistics.mean([r.get("decider_cost_usd", 0.0) for r in rs]), 6
        ),
        "decider_calls_per_run": round(statistics.mean([r["decider_calls"] for r in rs]), 2),
        "decider_wait_s": median_ci(waits, rng),
        "decider_errors": sum(1 for d in decisions if "error" in d),
        "harness_tests_per_run": round(
            statistics.mean([r["harness_tests"] for r in rs]), 2
        ),
        "early_fires": sum(1 for d in decisions if d.get("acted") and not d["untested"]),
        "early_fire_steps": sorted({d["step"] for d in decisions
                                    if d.get("acted") and not d["untested"]}),
        "choices_after_an_edit": dict(sorted(Counter(
            d.get("choice", "error") for d in decisions if d["untested"]
        ).items())),
        "vs_as_is": {
            "pairs": len(paired),
            "diff_s": median_ci(paired, rng),
            "wilcoxon": wilcoxon(paired),
        } if rs and rs[0]["arm"] != "as_is" else None,
    }


def summarize(raw_files: list) -> tuple[dict, str]:
    runs = load_runs(raw_files)
    rng = random.Random(SEED)
    tasks = sorted({r["task"] for r in runs})
    arms = [a for a in ARMS if any(r["arm"] == a for r in runs)]
    base = {(r["task"], r["run"]): r for r in runs if r["arm"] == "as_is"}
    s = {
        "model": runs[0]["model"],
        "source": [display_path(f) for f in raw_files],
        "runs": len(runs),
        "cost_usd": round(sum(r["cost_usd"] for r in runs), 4),
        "replaced_call_s": median_ci(pick_calls(runs), rng),
        "decider_wait_by_tokens": {
            kind: wait_by_size(runs, kind, rng) for kind in ("api", "local")
            if any(r["arm"].startswith(kind + "_") for r in runs)
        },
        "by_task": {},
        "both_tasks": {},
    }
    for task in tasks:
        s["by_task"][task] = {
            arm: arm_summary(
                [r for r in runs if r["task"] == task and r["arm"] == arm], base, rng
            )
            for arm in arms
        }
    s["both_tasks"] = {
        arm: arm_summary([r for r in runs if r["arm"] == arm], base, rng) for arm in arms
    }
    return s, render_md(s)


def render_md(s: dict) -> str:
    def ci(d, digits=2):
        if not d or d.get("median") is None:
            return "n/a"
        return f"{d['median']:.{digits}f} ({d['lo']:.{digits}f} to {d['hi']:.{digits}f})"

    def rate(p):
        if p["rate"] is None:
            return "n/a"
        return f"{p['k']}/{p['n']} ({p['lo']:.0%} to {p['hi']:.0%})"

    def table(block: dict) -> list:
        rows = [
            "| arm | passed (95% CI) | task s, median (95% CI) | vs as_is, s (95% CI) "
            "| Wilcoxon p | model calls, mean | decider calls, mean | decider wait s "
            "| early fires "
            "| cost/run $ |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for arm, a in block.items():
            vs = a["vs_as_is"]
            diff = ci(vs["diff_s"]) if vs else "baseline"
            p = vs["wilcoxon"]["p"] if vs else None
            p = "n/a" if p is None else "<0.0001" if p < 0.0001 else f"{p:.4f}"
            wait = ci(a["decider_wait_s"], 3) if a["decider_calls_per_run"] else "n/a"
            rows.append(
                f"| {arm} | {rate(a['pass'])} | {ci(a['task_s'])} | {diff} | {p} "
                f"| {a['model_calls_mean']:g} | {a['decider_calls_per_run']:g} | {wait} "
                f"| {a['early_fires']} | {a['cost_per_run_usd']:.4f} |"
            )
        return rows

    lines = [
        "# Results",
        "",
        f"Model {s['model']}, {s['runs']} runs, about ${s['cost_usd']:.2f} in all. "
        f"Made by analyze.py from {', '.join(s['source'])}. Do not edit by hand.",
        "",
        "The call a decision model is meant to replace, an as_is model call that only "
        f"asked to run the tests, took a median of {ci(s['replaced_call_s'])} s "
        f"over {s['replaced_call_s']['n']} calls.",
        "",
        "Negative differences mean faster than as_is. Each difference pairs a run with "
        "the as_is run of the same task and round.",
        "",
        "## Both tasks",
        "",
        *table(s["both_tasks"]),
        "",
        "## What the decision models chose after an edit",
        "",
        "Every answer a decision model gave while code had changed and the tests had not "
        "run since, by arm.",
        "",
        *[f"- {arm}: {a['choices_after_an_edit']}" for arm, a in s["both_tasks"].items()
          if a["choices_after_an_edit"]],
        "",
        "Early fires (tests run on a decision model's word with no code changed since the "
        "last test run) came at step "
        + ", ".join(sorted({str(x) for a in s["both_tasks"].values()
                            for x in a["early_fire_steps"]}) or ["none"]) + ".",
        "",
        "## Decision model wait by state size",
        "",
        "| decision model | input tokens | calls | seconds, median (95% CI) |",
        "|---|---|---|---|",
        *[f"| {kind} | {b['from_tokens']:,} to {b['to_tokens'] - 1:,} | {b['n']} | {ci(b, 3)} |"
          if b["to_tokens"] else
          f"| {kind} | {b['from_tokens']:,} or more | {b['n']} | {ci(b, 3)} |"
          for kind, bands in s["decider_wait_by_tokens"].items() for b in bands],
        "",
        "## Where the time went, per run",
        "",
        "Means over all runs of each arm. Model seconds add up every model call, from "
        "sending it to the end of its answer. Decider seconds add up every decision model "
        "call the same way. Uncached input tokens are the model's input tokens that the "
        "prompt cache did not cover.",
        "",
        "| arm | model calls | model s | decider s | model input tokens "
        "| uncached input tokens | harness test runs | decider errors |",
        "|---|---|---|---|---|---|---|---|",
        *[f"| {arm} | {a['model_calls_mean']:g} | {a['model_s_per_run']:.2f} "
          f"| {a['decider_wait_s_per_run']:.2f} | {a['model_input_tokens_per_run']:,} "
          f"| {a['model_uncached_input_tokens_per_run']:,} "
          f"| {a['harness_tests_per_run']:g} | {a['decider_errors']} |"
          for arm, a in s["both_tasks"].items()],
    ]
    for task, block in s["by_task"].items():
        lines += ["", f"## {task}", "", *table(block)]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("files", nargs="*", type=Path, help="run files (default: data/raw/)")
    ap.add_argument(
        "--check", action="store_true",
        help="recompute results/ from data/raw/ and fail if anything changed"
    )
    args = ap.parse_args(argv)
    if args.check and args.files:
        ap.error("--check reads data/raw/ only")
    files = args.files or sorted(RAW.glob("*.jsonl"))
    missing = [f for f in files if not f.is_file()]
    if missing:
        ap.error(f"no such file: {missing[0]}")
    if not files:
        print("No run files in data/raw/.", file=sys.stderr)
        return 1
    summary, md = summarize(files)
    blob = json.dumps(summary, indent=1) + "\n"
    if args.check:
        stale = [
            name for name, text in (("summary.json", blob), ("summary.md", md))
            if not (OUT / name).is_file() or (OUT / name).read_text() != text
        ]
        if stale:
            print(f"results/ is out of date: {', '.join(stale)}. Run python3 analyze.py.")
            return 1
        print("results/ matches data/raw/.")
        return 0
    out = OUT if not args.files else ROOT / "out" / files[0].stem
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(blob)
    (out / "summary.md").write_text(md)
    print(md)
    print(f"Wrote {display_path(out / 'summary.md')} and summary.json.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
