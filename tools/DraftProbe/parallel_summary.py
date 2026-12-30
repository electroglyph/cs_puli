"""Summarize parallel bursts and compare emitted IDs to the greedy target suite."""
import csv
import json
import sys
from pathlib import Path
from statistics import median


def check(ok, message):
    if not ok:
        sys.exit(message)


def summarize(bursts):
    # Use a shared clock per burst. Some requests can start decoding before
    # the last prefill ends, so these intervals can overlap.
    requests = [r for b in bursts for r in b["results"]]
    wall = sum(max(r["End"] for r in b["results"]) for b in bursts)
    prefill = sum(max(r["First"] for r in b["results"]) for b in bursts)
    decode = wall - sum(min(r["First"] for r in b["results"]) for b in bursts)
    output = sum(len(r["Ids"]) for r in requests)
    return (sum(r["Input"] for r in requests) / prefill,
            (output - len(requests)) / decode,
            median((len(r["Ids"]) - 1) / (r["End"] - r["First"]) for r in requests),
            output / wall)


writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["backend", "device", "parallel", "prefill_tok_s", "generation_tok_s",
                 "median_request_generation_tok_s", "end_to_end_tok_s", "accepted", "proposed", "exact", "requests"])
for path in map(Path, sys.argv[1:]):
    with path.open() as source:
        data = [json.loads(line) for line in source]
    devices = {(r["backend"], r["device"]) for r in data}
    check(len(devices) == 1, f"{path}: expected one device")
    backend, device = devices.pop()
    # Device indices are local to each machine. Match named log pairs first.
    if path.name.startswith("dflash-parallel-"):
        ref_path = path.with_name(path.name.replace("dflash-parallel-", "dflash-suite-", 1))
    else:
        ref_path = path.with_name(f"dflash-suite-{backend.lower()}{device}.jsonl")
    with ref_path.open() as source:
        refs = {r["name"]: r for r in map(json.loads, source) if r["mode"] == "target" and r["run"] == 1}
    check(all((r["backend"], r["device"]) == (backend, device) for r in refs.values()),
          f"{path}: reference backend or device differs")
    names = [name for name in refs if name not in ("JSON", "Translation", "Fact")]
    check(len(names) == 8, f"{path}: missing reference tasks")
    check({r["parallel"] for r in data} == {1, 2, 4, 8, 16}, f"{path}: incomplete concurrency sweep")
    for parallel in (1, 2, 4, 8, 16):
        rows = [b for b in data if b["parallel"] == parallel]
        expected = [(run, offset) for run in range(1, 4) for offset in range(0, len(names), parallel)]
        check([(b["run"], b["offset"]) for b in rows] == expected, f"{path}: missing or duplicate burst")
        exact = 0
        for b in rows:
            check(len(b["results"]) == parallel and 0 <= b["accepted"] <= b["proposed"],
                  f"{path}: invalid burst")
            check((b["proposed"] > 0) == (parallel < 16),
                  f"{path}: unexpected DFlash activity at {parallel} requests, run {b['run']}, offset {b['offset']}")
            for i, r in enumerate(b["results"]):
                ref = refs[names[(b["offset"] + i) % len(names)]]
                check(r["Name"] == ref["name"] and r["Input"] == ref["input"] and 0 < r["First"] < r["End"],
                      f"{path}: invalid request")
                exact += r["Ids"] == ref["ids"][:96]
        passes = [summarize([b for b in rows if b["run"] == run]) for run in range(1, 4)]
        rates = [f"{median(values):.1f}" for values in zip(*passes)]
        writer.writerow([backend, device, parallel, *rates, sum(b["accepted"] for b in rows),
                         sum(b["proposed"] for b in rows), exact, len(rows) * parallel])
