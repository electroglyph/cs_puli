"""Rebuild or check the three README comparisons from the checked-in measurements."""
import argparse
import csv
import io
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOGS = ROOT / "benchmarks"
# A Vulkan device number only identifies a GPU within one host.
DEVICES = {
    "cuda0": ("RTX 3090 Ti", "CUDA"),
    "vulkan1": ("RTX 3090 Ti", "Vulkan"),
    "vulkan0": ("Arc A770", "Vulkan"),
    "radeon-8060s": ("Radeon 8060S", "Vulkan"),
}
TASKS = {
    "JSON": "Single JSON object", "Extraction": "Records to JSON", "Copy": "Repeated text",
    "Translation": "Translation", "Math": "Math", "Fact": "Factual answer", "Python": "Python",
    "SQL": "SQL", "Explanation": "Explanation", "Description": "Description", "Story": "Story",
    "Pooled": "**Pooled generation**",
}


def summarize(mode, devices=DEVICES, logs=LOGS):
    reference = None
    for suffix, (gpu, backend) in devices.items():
        path = logs / f"dflash-{mode}-{suffix}.jsonl"
        if mode == "suite":
            with path.open() as source:
                workload = [(r["mode"], r["run"], r["name"], r["text"], r["input"]) for r in map(json.loads, source)]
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


def prefill(log, devices=DEVICES):
    for kind, tokens in (("long", 2263), ("short", 159)):
        for gpu, backend in devices.values():
            title = f"{gpu} / {backend.lower()} / {kind}"
            blocks = [s for s in log.split("\n\n") if s.startswith(title + "\n")]
            if len(blocks) != 1 or f", {tokens} input tokens," not in blocks[0]:
                sys.exit(f"Expected one {tokens}-token benchmark for {title}")
            lines = blocks[0].splitlines()
            # Driver diagnostics can interleave with the CLI's CSV records.
            records = [s for s in lines if s.startswith("run,requests,") or re.match(r"^\d+,", s)]
            if not any(re.fullmatch(r"Accepted \d+ of [1-9]\d* proposed tokens\.", s) for s in lines):
                sys.exit(f"{title}: missing DFlash proposals")
            rows = list(csv.DictReader(records))
            if [r["run"] for r in rows] != ["1", "2", "3"] or any(r["requests"] != "1" for r in rows):
                sys.exit(f"{title}: expected three single-request runs")
            for row in rows:
                first = float(row["mean_ttft_ms"]) / 1000
                remaining = float(row["wall_s"]) - first
                if not (math.isfinite(remaining) and 0 < first and 0 < remaining and 1 < int(row["generated"]) <= 128):
                    sys.exit(f"{title}: invalid prefill timing or output count")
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
    alignment[0] = "---"
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(alignment) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return document[:start] + "\n".join(lines) + document[end:]


def render(doc, devices, suite, parallel, timings):
    labels = {(gpu, backend.lower()): f"{gpu} {backend}" for gpu, backend in devices.values()}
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
    summary = []
    for gpu, backend in devices.values():
        key = gpu, backend.lower()
        burst = next(r for r in parallel if (r["gpu"], r["backend"].lower()) == key and r["parallel"] == "8")
        prefill_rates = [median(float(r["prefill_tokens_per_s"]) for r in timings
                                if (r["gpu"], r["backend"], r["prompt_tokens"]) == (gpu, backend, length))
                         for length in (159, 2263)]
        values = [*prefill_rates, float(rates[gpu, backend.lower(), "Pooled", "default"]),
                  float(burst["generation_tok_s"])]
        summary.append([labels[key], *(f"{value:,.1f}" for value in values)])
    doc = table(doc, "DFlash throughput",
                ["GPU", "Prefill, 159 tokens", "Prefill, 2,263 tokens",
                 "Generation, 1 request", "Generation, 8 requests total"], summary)
    return doc


def report():
    suite = list(summarize("suite"))
    parallel = list(summarize("parallel"))
    timings = list(prefill((LOGS / "draft-verification-linux-x64.txt").read_text()))
    doc = render((ROOT / "README.md").read_text(), DEVICES, suite, parallel, timings)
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
