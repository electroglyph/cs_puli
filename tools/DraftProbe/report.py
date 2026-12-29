"""Rebuild or check the three README comparisons from the checked-in measurements."""
import argparse
import csv
import io
import json
import subprocess
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOGS = ROOT / "benchmarks"
DRAFT = "electroglyph/Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64-v2"
REVISION = "949d0b0ae93897c708bc64bcd556d359a930204a"
WEIGHTS_SHA256 = "9cc5167b8f977c8ed4f1d70539921ed86137964bfc65e3a2343bb0e50f497862"
# A Vulkan device number only identifies a GPU within one host.
DEVICES = {
    "cuda0": ("RTX 3090 Ti", "CUDA"),
    "vulkan1": ("RTX 3090 Ti", "Vulkan"),
    "vulkan0": ("Arc A770", "Vulkan"),
}
TASKS = {
    "JSON": "Single JSON object", "Extraction": "Records to JSON", "Copy": "Repeated text",
    "Translation": "Translation", "Math": "Math", "Fact": "Factual answer", "Python": "Python",
    "SQL": "SQL", "Explanation": "Explanation", "Description": "Description", "Story": "Story",
    "Pooled": "**Pooled generation**",
}


def summarize(mode):
    reference = None
    for suffix, (gpu, backend) in DEVICES.items():
        path = LOGS / f"dflash-{mode}-{suffix}.jsonl"
        with path.open() as source:
            rows = list(map(json.loads, source))
        for r in rows:
            expected = None if mode == "suite" and r.get("mode") == "target" else WEIGHTS_SHA256
            if r.get("draft_sha256") != expected:
                sys.exit(f"{path}: expected {DRAFT} or a target-only baseline")
        if mode == "suite":
            workload = [(r["mode"], r["run"], r["name"], r["text"], r["input"]) for r in rows]
            if reference is None:
                reference = workload
            elif workload != reference:
                sys.exit(f"{path}: prompts, input lengths or run order differ across GPUs")
        result = subprocess.check_output(
            [sys.executable, HERE / f"{mode}_summary.py", path], text=True)
        for row in csv.DictReader(io.StringIO(result)):
            if row["backend"].lower() != backend.lower():
                sys.exit(f"{path}: unexpected backend")
            count = row["runs" if mode == "suite" else "requests"]
            if row["exact"] != count:
                print(f"Warning: {path} has output mismatches. Check the exact counts.", file=sys.stderr)
            yield {"gpu": gpu, **row}


def prefill():
    log = (LOGS / "draft-verification-linux-x64.txt").read_text()
    if not log.startswith(f"DFlash checkpoint: {DRAFT} @ {REVISION}\n"):
        sys.exit("Unexpected drafter revision in the CLI log")
    for kind, tokens in (("long", 2263), ("short", 159)):
        for gpu, backend in DEVICES.values():
            title = f"{gpu} / {backend.lower()} / {kind}"
            blocks = [s for s in log.split("\n\n") if s.startswith(title + "\n")]
            if len(blocks) != 1 or f", {tokens} input tokens," not in blocks[0]:
                sys.exit(f"Expected one {tokens}-token benchmark for {title}")
            lines = blocks[0].splitlines()
            start = next(i for i, line in enumerate(lines) if line.startswith("run,requests,"))
            end = next(i for i in range(start, len(lines)) if lines[i].startswith("Accepted "))
            rows = list(csv.DictReader(lines[start:end]))
            if [r["run"] for r in rows] != ["1", "2", "3"] or any(r["requests"] != "1" for r in rows):
                sys.exit(f"{title}: expected three single-request runs")
            for row in rows:
                first = float(row["mean_ttft_ms"]) / 1000
                remaining = float(row["wall_s"]) - first
                rate = (int(row["generated"]) - 1) / remaining
                yield dict(gpu=gpu, backend=backend, prompt_tokens=tokens, run=row["run"],
                           generated=row["generated"], wall_s=row["wall_s"], mean_ttft_ms=row["mean_ttft_ms"],
                           prefill_tokens_per_s=f"{tokens / first:.4f}", generation_tokens_per_s=f"{rate:.4f}")


def as_csv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def table(document, heading, header, rows):
    start = document.index("\n| ", document.index("\n## " + heading + "\n")) + 1
    end = document.index("\n\n", start)
    alignment = ["---:"] * len(header)
    if header[0] != "Prompt tokens":
        alignment[0] = "---"
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(alignment) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return document[:start] + "\n".join(lines) + document[end:]


def report():
    suite = list(summarize("suite"))
    parallel = list(summarize("parallel"))
    timings = list(prefill())
    labels = {(gpu, backend.lower()): f"{gpu} {backend}" for gpu, backend in DEVICES.values()}
    doc = (ROOT / "README.md").read_text()
    fields = ["prefill_tok_s", "generation_tok_s", "median_request_generation_tok_s", "end_to_end_tok_s"]
    # At 16 requests all verification rows are occupied by target tokens.
    bursts = [[labels[r["gpu"], r["backend"].lower()], r["parallel"],
               *(f"{float(r[k]):,.1f}" for k in fields)] for r in parallel if r["parallel"] != "16"]
    doc = table(doc, "Parallel DFlash requests",
                ["GPU", "Requests", "Prefill", "Generation, total", "Generation, per request",
                 "Output including prefill"], bursts)
    rates = {(r["gpu"], r["backend"].lower(), r["task"], r["mode"]): r["generation_tok_s"] for r in suite}
    tasks = []
    for task, name in TASKS.items():
        pairs = [" / ".join(rates[gpu, backend, task, mode] for mode in ("default", "wide"))
                 for gpu, backend in labels]
        tasks.append([name, *pairs])
    doc = table(doc, "Single-request DFlash generation by prompt", ["Prompt", *labels.values()], tasks)
    inputs = []
    for length in (159, 2263):
        cells = [f"{length:,}"]
        for gpu, backend in DEVICES.values():
            value = median(float(r["prefill_tokens_per_s"]) for r in timings
                           if (r["gpu"], r["backend"], r["prompt_tokens"]) == (gpu, backend, length))
            cells.append(f"{value:,.1f}")
        inputs.append(cells)
    doc = table(doc, "DFlash prefill", ["Prompt tokens", *labels.values()], inputs)
    return {LOGS / "dflash-suite-linux-x64.csv": as_csv(suite),
            LOGS / "dflash-parallel-linux-x64.csv": as_csv(parallel),
            LOGS / "draft-prefill-generation-linux-x64.csv": as_csv(timings),
            ROOT / "README.md": doc}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="update CSVs and README instead of checking")
    args = parser.parse_args()
    for path, content in report().items():
        if args.write:
            path.write_text(content)
        elif path.read_text() != content:
            sys.exit(f"{path.name} is out of date. Run report.py --write.")
