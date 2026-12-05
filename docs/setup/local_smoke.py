"""Load the local decision model and ask it one question 6 times. The first call warms up.

    .venv/bin/python docs/setup/local_smoke.py

The state is the agent's system prompt, its checkout task, and one edit with its result.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import deciders  # noqa: E402

d = deciders.StrandsDecider(device="mps")
print(f"loaded {d.checkpoint} on {d.device} in {d.load_s} s")
system = (ROOT / "prompts" / "system.md").read_text()
task = (ROOT / "prompts" / "task-checkout.md").read_text()
items = [
    {"role": "developer", "content": system}, {"role": "user", "content": task},
    {"type": "function_call", "call_id": "c1", "name": "edit_file",
     "arguments": '{"path":"prices.py","old_text":"a","new_text":"b"}'},
    {"type": "function_call_output", "call_id": "c1", "output": "Edited prices.py."},
]
for i in range(6):
    r = d.decide(items)
    probs = {k: round(v, 3) for k, v in r["probs"].items()}
    print(i, r["choice"], probs, r["latency_s"], "s", r.get("input_tokens"), "tokens")
