"""Draw the setup logs in docs/setup/logs/ as PNG screenshots, with headless Chrome.

    python3 docs/setup/render.py

Each log is the real output of one setup step, saved as it ran. Before drawing, the
script swaps the home folder for ~ and cuts long runs of lines it names in CUTS, and
every cut shows in the picture as a line in brackets. Needs Google Chrome.
"""
from __future__ import annotations

import html
import os
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
WIDTH = 1200

# The look of the article's other figures: cloth ground, white terminal card, a Menlo kicker
# over a gold rule, Helvetica, and dark gold only on the commands. System fonts only, so the
# render needs no network.
GROUND, CARD, RULE, GOLD = "#F4F1EA", "#FFFFFF", "#C9C4B8", "#C9922B"
INK, INK2, GOLD_INK = "#14120E", "#4A463D", "#654A0D"

STEPS = [
    ("1-install", "Step 1 of 5. Install the local model's package in Python 3.12",
     "uv, then strands-decider 0.4.0 from PyPI. The API arms need none of this."),
    ("2-download", "Step 2 of 5. Download the local decision model",
     "StrandsAgents/strands-decider-E2B-gemma4-v2-2611 from Hugging Face, 10.3 GB."),
    ("3-first-decision", "Step 3 of 5. Load it on the Mac's GPU and ask one question 6 times",
     "The state is the agent's prompt, its task and one edit. The first call warms up."),
    ("4-dry-run", "Step 4 of 5. One run of each API arm on both tasks",
     "The agent and the Decisions API both run on OpenAI. All 8 runs passed."),
    ("5-delete", "Step 5 of 5. After the full run, delete the local model",
     "Hugging Face's own cache command, so the shared blob files go too. It freed 10.3 GB."),
]

# Lines to drop: progress bars and a library deprecation warning. Each dropped run of
# lines becomes one "[n lines cut: why]" line in the picture.
CUTS = [
    (re.compile(r"^ \+ "), "installed package list, in requirements-local.txt"),
    (re.compile(r"Fetching \d+ files|Loading weights"), "progress bars"),
    (re.compile(r"FutureWarning|output = func\("), "a transformers deprecation warning"),
    (re.compile(r"^Hint: |^Warning: You are sending"), "Hugging Face CLI hints"),
    (re.compile(r"s user .* cpu .* total$"), "the shell's timing line"),
]


def clean(text: str) -> list:
    home = os.path.expanduser("~")
    # A progress bar redraws itself with carriage returns. Keep what the screen showed last.
    lines = [ln.split("\r")[-1] for ln in text.replace(home, "~").split("\n")]
    out, run_why, run_n = [], None, 0
    for line in lines:
        if not line.strip():
            continue
        why = next((w for pat, w in CUTS if pat.search(line)), None)
        if why and why == run_why:
            run_n += 1
            continue
        if run_why:
            out.append(("cut", f"[{run_n} line{'s' if run_n > 1 else ''} cut: {run_why}]"))
        run_why, run_n = (why, 1) if why else (None, 0)
        if not why:
            out.append(("cmd" if line.startswith("$ ") else "out", line))
    if run_why:
        out.append(("cut", f"[{run_n} line{'s' if run_n > 1 else ''} cut: {run_why}]"))
    return out


def mono_size(lines: list) -> int:
    """The largest type size, up to 19 px, at which the longest output line fits on one
    line. A mono character is about 0.6 of the size wide. Never below 16 px."""
    room = WIDTH - 2 * 48 - 2 * 24 - 2
    longest = max((len(t) for kind, t in lines if kind == "out"), default=1)
    return max(16, min(19, int(room / (0.6 * longest))))


def page(title: str, note: str, lines: list) -> str:
    # "Step 1 of 5. Install ..." becomes the kicker STEP 1 OF 5 over the title "Install ..."
    kicker, title = title.split(". ", 1)
    kicker = kicker.upper()
    size = mono_size(lines)
    rows = "".join(
        f'<div class="{kind}">{html.escape(text) or "&nbsp;"}</div>' for kind, text in lines
    )
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<style>
html,body{{margin:0;background:{GROUND};}}
body{{width:{WIDTH}px;padding:40px 48px 48px;box-sizing:border-box;font-family:Helvetica,Arial,sans-serif;}}
.kicker{{font-family:Menlo,monospace;font-size:20px;letter-spacing:2px;color:{GOLD_INK};
  padding-bottom:12px;border-bottom:2px solid {GOLD};margin-bottom:22px;}}
h1{{margin:0 0 8px;font-size:30px;font-weight:700;color:{INK};line-height:1.3;}}
p{{margin:0 0 24px;font-size:22px;color:{INK2};line-height:1.35;}}
.term{{background:{CARD};border:1px solid {RULE};border-radius:4px;padding:24px;
  font-family:Menlo,monospace;font-size:{size}px;line-height:1.45;color:{INK};
  overflow-wrap:anywhere;}}
.term div{{white-space:pre-wrap;}}
.cmd{{color:{GOLD_INK};font-weight:700;}}
.cut{{color:{INK2};}}
</style></head><body>
<div class="kicker">{html.escape(kicker)}</div>
<h1>{html.escape(title)}</h1><p>{html.escape(note)}</p>
<div class="term">{rows}</div>
<div id="end"></div>
</body></html>"""


def render(name: str, title: str, note: str) -> Path:
    lines = clean((HERE / "logs" / f"{name}.log").read_text())
    out = HERE / f"{name}.png"
    with tempfile.TemporaryDirectory(prefix="setup-shot-") as tmp_dir:
        tmp = Path(tmp_dir)
        src = tmp / f"{name}.html"
        src.write_text(page(title, note, lines))
        # Measure the page height first, then shoot at exactly that height.
        probe = tmp / "probe.html"
        probe.write_text(src.read_text().replace(
            '<div id="end"></div>',
            '<div id="end"></div><script>document.title=String(document.body.scrollHeight)'
            '</script>'))
        title_dump = subprocess.run(
            [CHROME, "--headless=new", "--disable-gpu", f"--window-size={WIDTH},400",
             "--virtual-time-budget=4000", "--dump-dom", probe.as_uri()],
            capture_output=True, text=True, timeout=120,
        )
        height = int(re.search(r"<title>(\d+)</title>", title_dump.stdout).group(1))
        subprocess.run(
            [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
             "--force-device-scale-factor=2", f"--window-size={WIDTH},{height}",
             "--virtual-time-budget=4000", f"--screenshot={out}", src.as_uri()],
            capture_output=True, text=True, timeout=120, check=True,
        )
    return out


def main() -> None:
    for name, title, note in STEPS:
        print(render(name, title, note).relative_to(HERE.parents[1]))


if __name__ == "__main__":
    main()
