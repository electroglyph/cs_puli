"""Validate balanced production trials and matched-anchor DFlash diagnostics."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ORDER = [0, 1, 2, 2, 1]
MIX = ["Copy", "Python", "SQL", "Math", "Explanation", "Description", "Story", "Extraction"]


def check(test, message):
    if not test:
        raise ValueError(message)


def load(path):
    with path.open() as stream:
        rows = list(map(json.loads, stream))
    check(rows and len({(r["backend"], r["device"]) for r in rows}) == 1, f"Invalid device: {path}")
    checkpoints = {}
    for r in rows:
        version = r["version"]
        check(version in range(3), f"Wrong version: {path}")
        digest = r["draft_sha256"]
        if version == 0:
            check(digest is None, f"Unexpected target checkpoint: {path}")
        else:
            check(isinstance(digest, str) and digest, f"Missing draft checkpoint: {path}")
            check(checkpoints.setdefault(version, digest) == digest, f"Mixed draft checkpoints: {path}")
    return rows


def metrics(rows, refs):
    outputs = [o for b in rows for o in b["results"]]
    matches = sum(o["Ids"] == refs[o["Name"]][:len(o["Ids"])] for o in outputs)
    first = sum(min(o["First"] for o in b["results"]) for b in rows)
    emitted = sum(len(o["Ids"]) for o in outputs)
    wall = sum(max(o["End"] for o in b["results"]) for b in rows)
    decode = wall - first
    prefill = sum(max(o["First"] for o in b["results"]) for b in rows)
    return dict(requests=len(outputs), exact=matches,
                mean_first_ms=round(1000 * first / len(rows), 2),
                mean_last_first_ms=round(1000 * prefill / len(rows), 2),
                mean_wall_ms=round(1000 * wall / len(rows), 2),
                prefill=round(sum(o["Input"] for o in outputs) / prefill, 2),
                generation=round((emitted - len(outputs)) / decode, 2),
                end_to_end=round(emitted / wall, 2),
                accepted=sum(r["accepted"] for r in rows), proposed=sum(r["proposed"] for r in rows))


def production(tag, data):
    singles = [b["results"][0] for b in data if b["pass"] == 0 and b["concurrency"] == 1]
    refs = {o["Name"]: o["Ids"] for o in singles}
    inputs = {o["Name"]: o["Input"] for o in singles}
    check(len(refs) == 16 and len(data) == 115, f"Incomplete comparison: {tag}")
    cases = {}
    groups = {}
    for p, version in enumerate(ORDER):
        for n in (1, 2, 4, 8):
            rows = [b for b in data if b["pass"] == p and b["concurrency"] == n]
            names = list(refs) if n == 1 else MIX
            batches = [names[i:i+n] for i in range(0, len(names), n)]
            if p >= 3:
                batches.reverse()
            check([[o["Name"] for o in b["results"]] for b in rows] == batches, f"Wrong batches: {tag}")
            for b in rows:
                check(b["version"] == version and 0 <= b["accepted"] <= b["proposed"]
                      and bool(b["proposed"]) == bool(version), f"Wrong configuration: {tag}")
                for o in b["results"]:
                    ref = refs[o["Name"]]
                    check(o["Input"] == inputs[o["Name"]] and 0 < o["First"] < o["End"]
                          and len(o["Ids"]) == (len(ref) if n == 1 else 96), f"Invalid request: {tag}")
            groups[p, n] = rows
    for name in refs:
        cases[name] = [[b for b in groups[p, 1] if b["results"][0]["Name"] == name] for p in range(5)]
    cases["Original11"] = [[b for b in groups[p, 1] if b["results"][0]["Name"] in list(refs)[:11]] for p in range(5)]
    for n in (1, 2, 4, 8):
        cases[f"All@{n}"] = [groups[p, n] for p in range(5)]
    summary = []
    for name, passes in cases.items():
        for version in range(3):
            runs = [p for p in range(5) if ORDER[p] == version]
            selected = [b for p in runs for b in passes[p]]
            baseline = {o["Name"]: o["Ids"] for b in passes[0] for o in b["results"]}
            same_batch = metrics(selected, baseline)["exact"]
            rates = [metrics(passes[p], refs)["generation"] for p in runs]
            summary.append(dict(device=tag, workload=name, version=version, **metrics(selected, refs), exact_same_batch=same_batch,
                                first_pass=rates[0], second_pass=rates[1] if version else ""))
    return refs, summary


def diagnostic(tag, rows, refs):
    samples = {(r["name"], r["width"], r["version"]): r["matches"] for r in rows}
    widths = (3, 6 if rows[0]["backend"] == "cuda" else 7, 15)
    check(len(samples) == len(rows) == 2 * len(widths) * len(refs), "Missing or duplicate traces")
    for width in widths:
        for name in [*refs, "All"]:
            counts = Counter()
            for task in (refs if name == "All" else [name]):
                length = len(refs[task]) - 1
                traces = [samples[task, width, v] for v in (1, 2)]
                for v, trace in enumerate(traces, 1):
                    check(len(trace) == length and all(0 <= m <= min(width, length-i)
                          for i, m in enumerate(trace)), f"Invalid prefix: {task}")
                    # One verification step emits the matching prefix plus a target token.
                    index = 0
                    while index < length:
                        counts[f"rounds{v}"] += 1
                        index += trace[index] + 1
                # Exclude truncated suffixes from the comparison of full-width anchors.
                for i in range(length - width + 1):
                    a, b = traces[0][i], traces[1][i]
                    counts["anchors"] += 1
                    counts["v1"] += a
                    counts["v2"] += b
                    counts["wins1"] += a > b
                    counts["wins2"] += b > a
                    counts["tie"] += a == b
                    counts["hit1"] += a > 0
                    counts["hit2"] += b > 0
            n = counts["anchors"]
            yield dict(device=tag, workload=name, width=width, anchors=n,
                       v1_mean=round(counts["v1"]/n, 4), v2_mean=round(counts["v2"]/n, 4),
                       **{k: counts[k] for k in ("wins1", "tie", "wins2", "hit1", "hit2", "rounds1", "rounds2")})


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rates, quality = [], []
    for path in sorted(root.glob("compare-*.jsonl")):
        tag = path.stem.removeprefix("compare-")
        data = load(path)
        refs, summary = production(tag, data)
        rates.extend(summary)
        traces = load(root / f"anchors-{tag}.jsonl")
        for field in ("device", "backend"):
            check(traces[0][field] == data[0][field], f"Device mismatch: {tag}")
        quality.extend(diagnostic(tag, traces, refs))
    check(rates, "No comparison runs")
    write(root / "performance.csv", rates)
    write(root / "prediction.csv", quality)
