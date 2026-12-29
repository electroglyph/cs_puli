"""Validate a single-device production suite and write per-task and pooled rates."""
import csv
import json
import sys
from collections import defaultdict
from statistics import median


def check(condition, message):
    if not condition:
        sys.exit(message)


def rates(rows):
    def generated(row):
        return len(row["ids"]) - 1

    prefill = [r["input"] / r["first"] for r in rows]
    generation = [generated(r) / r["decode"] for r in rows]
    if len(rows) == 3:
        return median(prefill), median(generation)
    return (sum(r["input"] for r in rows) / sum(r["first"] for r in rows),
            sum(map(generated, rows)) / sum(r["decode"] for r in rows))


writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["backend", "device", "task", "mode", "width", "prefill_tok_s", "generation_tok_s",
                 "speedup", "accepted", "proposed", "acceptance_pct", "exact", "runs"])
for path in sys.argv[1:]:
    with open(path) as source:
        data = [json.loads(line) for line in source]
    devices = {(r["backend"], r["device"]) for r in data}
    check(len(devices) == 1, f"{path}: expected one device")
    backend, device = devices.pop()
    widths = {"target": 0, "default": 6 if backend == "Cuda" else 7, "wide": 15}
    tasks = defaultdict(lambda: defaultdict(list))
    for row in data:
        mode = row["mode"]
        check(widths.get(mode) == row["width"], f"{path}: unexpected width")
        check(0 <= row["accepted"] <= row["proposed"] and (row["proposed"] > 0) == (mode != "target"),
              f"{path}: inconsistent proposal counts")
        tasks[row["name"]][mode].append(row)
    check(len(tasks) == 11, f"{path}: incomplete task list")
    pooled = defaultdict(list)
    for name, modes in tasks.items():
        for mode in widths:
            rows = modes[mode]
            check(sorted(r["run"] for r in rows) == [1, 2, 3], f"{path}: missing or duplicate run for {name}/{mode}")
            ref = modes["target"][0]
            for r in rows:
                check((r["text"], r["input"]) == (ref["text"], ref["input"]), f"{path}: prompt changed")
                check(r["exact"] == (r["ids"] == ref["ids"]), f"{path}: incorrect match flag")
            pooled[mode].extend(rows)
    tasks["Pooled"] = pooled
    for name, modes in tasks.items():
        baseline = rates(modes["target"])[1]
        for mode, width in widths.items():
            rows = modes[mode]
            prefill, generation = rates(rows)
            accepted = sum(r["accepted"] for r in rows)
            proposed = sum(r["proposed"] for r in rows)
            writer.writerow([backend, device, name, mode, width, f"{prefill:.1f}", f"{generation:.1f}",
                             f"{generation / baseline:.2f}", accepted, proposed,
                             f"{100 * accepted / proposed:.1f}" if proposed else "",
                             sum(r["exact"] for r in rows), len(rows)])
