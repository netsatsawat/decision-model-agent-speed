"""Checks for analyze.py, against values worked out by hand or from published tables."""
import json
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze  # noqa: E402


def run(task, arm, i, total, success=True, decisions=(), calls=()):
    return {
        "task": task, "arm": arm, "run": i, "model": "gpt-6.2-sol", "total_s": total,
        "success": success, "model_calls": len(calls) or 4, "cost_usd": 0.005,
        "decider_cost_usd": 0.0, "decider_calls": len(decisions),
        "harness_tests": sum(1 for d in decisions if d.get("acted")),
        "decisions": list(decisions), "calls": list(calls), "tools": [],
    }


class StatsTests(unittest.TestCase):
    def test_wilcoxon_matches_exact_tables(self):
        # All 5 differences positive: only 1 of 32 sign patterns is as extreme, each way.
        self.assertEqual(analyze.wilcoxon([1, 2, 3, 4, 5])["p"], 0.0625)
        # n = 8 with W+ = 32: exact two-sided p = 14/256.
        self.assertEqual(analyze.wilcoxon([-1, 2, -3, 4, 5, 6, 7, 8])["p"], 0.0547)
        # Zeros are dropped before ranking.
        self.assertEqual(analyze.wilcoxon([0, 0, 1, 2, 3, 4, 5])["n"], 5)
        self.assertIsNone(analyze.wilcoxon([0, 0])["p"])

    def test_wilcoxon_handles_ties(self):
        out = analyze.wilcoxon([1, 1, -1, 2])
        self.assertEqual(out["w_plus"], 8.0)   # ranks 2, 2, (2), 4: positives 2 + 2 + 4
        self.assertEqual(out["p"], 0.5)

    def test_wilson_interval(self):
        w = analyze.wilson(20, 20)
        self.assertEqual((w["rate"], w["hi"]), (1.0, 1.0))
        self.assertAlmostEqual(w["lo"], 0.839, places=3)
        self.assertIsNone(analyze.wilson(0, 0)["rate"])

    def test_median_ci_brackets_the_median(self):
        ci = analyze.median_ci([1, 2, 3, 4, 5, 6, 7], random.Random(1))
        self.assertEqual(ci["median"], 4)
        self.assertLessEqual(ci["lo"], 4)
        self.assertGreaterEqual(ci["hi"], 4)


class SummaryTests(unittest.TestCase):
    def test_pairs_by_task_and_round_and_counts_early_fires(self):
        rows = []
        for i in range(1, 6):
            rows.append(run("checkout", "as_is", i, 10.0, calls=[
                {"tool_calls": ["read_file"], "latency_s": 2.0},
                {"tool_calls": ["run_tests"], "latency_s": 1.0},
            ]))
            rows.append(run("checkout", "api_front", i, 9.0, decisions=[
                {"choice": "run_tests", "probs": {}, "latency_s": 0.4, "acted": True,
                 "untested": False, "step": 2, "input_tokens": 1500},
            ]))
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        f = tmp / "runs.jsonl"
        f.write_text("\n".join(json.dumps(r) for r in rows))
        s, md = analyze.summarize([f])
        front = s["by_task"]["checkout"]["api_front"]
        self.assertEqual(front["vs_as_is"]["pairs"], 5)
        self.assertEqual(front["vs_as_is"]["diff_s"]["median"], -1.0)
        self.assertEqual(front["early_fires"], 5)
        self.assertEqual(s["replaced_call_s"]["median"], 1.0)
        self.assertEqual(front["early_fire_steps"], [2])
        self.assertEqual(s["decider_wait_by_tokens"]["api"][0]["median"], 0.4)
        self.assertIn("| api_front |", md)

    def test_uncached_input_leaves_out_cached_tokens(self):
        call = {"usage": {"input_tokens": 1500, "input_tokens_details": {"cached_tokens": 1280}}}
        self.assertEqual(analyze.uncached_input(call), 220)
        self.assertEqual(analyze.uncached_input({"usage": {"input_tokens": 90}}), 90)
        self.assertEqual(analyze.uncached_input({}), 0)

    def test_mixed_models_are_refused(self):
        a = run("checkout", "as_is", 1, 10.0)
        b = dict(run("checkout", "as_is", 2, 10.0), model="other")
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        f = tmp / "runs.jsonl"
        f.write_text(json.dumps(a) + "\n" + json.dumps(b))
        with self.assertRaises(SystemExit):
            analyze.summarize([f])


if __name__ == "__main__":
    unittest.main()
