"""Check crossover logs against single-request and same-burst greedy references."""
import argparse
import csv
import json
import sys
from pathlib import Path

from comparison_summary import MIX, check


def read(path):
    with path.open() as stream:
        return list(map(json.loads, stream))


def summarize(directory, device, cutoff, levels):
    baseline = {}
    reference = {
        r["Name"]: r["Ids"][:96]
        for b in read(Path(__file__).resolve().parents[2] / "benchmarks" / "draft-comparison" /
                      f"compare-{device}.jsonl")
        if b["version"] == 0 and b["concurrency"] == 1
        for r in b["results"] if r["Name"] in MIX
    }
    check(set(reference) == set(MIX), f"Missing references for {device}")
    modes = (0, 1) if cutoff is None else (0, 1, cutoff)
    for mode in modes:
        bursts = read(directory / f"{device}-{mode}.jsonl")
        check(len(bursts) == 3 * len(levels), f"Incomplete sweep for {device}/{mode}")
        draft_hash = None
        for n in levels:
            rows = [b for b in bursts if b["parallel"] == n]
            label = f"{device}/{mode}/{n}"
            check([b["run"] for b in rows] == [0, 1, 2], f"Missing trial at {label}")
            times = []
            proposed = accepted = single = paired = 0
            for b in rows:
                results, trial = b["results"], b["run"]
                if mode and draft_hash is None:
                    draft_hash = b["draft_sha256"]
                check(isinstance(draft_hash, str) and draft_hash if mode else draft_hash is None,
                      f"Missing draft checkpoint at {label}")
                check(b["backend"].lower() + str(b["device"]) == device and
                      b["threshold"] == mode and b["draft_sha256"] == draft_hash and
                      0 <= b["accepted"] <= b["proposed"], f"Wrong configuration at {label}")
                check([r["Name"] for r in results] == [MIX[(i + 3 * trial) % len(MIX)] for i in range(n)],
                      f"Unexpected task order at {label}")
                times.append(max(r["End"] for r in results))
                proposed += b["proposed"]
                accepted += b["accepted"]
                for i, r in enumerate(results):
                    name, ids = r["Name"], r["Ids"]
                    check(len(ids) == 96 and 0 < r["First"] <= r["End"], f"Invalid output at {label}")
                    key = (n, trial, i)
                    if mode == 0:
                        baseline[key] = ids
                    single += ids == reference[name]
                    paired += ids == baseline[key]
                    if ids != reference[name]:
                        j = next(j for j, (a, c) in enumerate(zip(reference[name], ids)) if a != c)
                        print(f"{label} trial {trial} slot {i} {name} index {j} "
                              f"{reference[name][j]} -> {ids[j]}", file=sys.stderr)
            if not mode or mode == cutoff and n >= cutoff:
                check(proposed == 0, f"Unexpected proposals at {label}")
            elif n <= 8:
                check(proposed > 0, f"Drafting did not resume at {label}")
            yield [device, n, mode, 3 * n, single, paired, proposed, accepted,
                   *(round(t, 4) for t in times), round(3 * 96 * n / sum(times), 2)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--pair", choices=["cuda0", "vulkan0", "vulkan1"],
                        help="Compare target-only and normal drafting without a cutoff trial")
    args = parser.parse_args()
    root = args.directory
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["device", "requests", "mode", "outputs", "exact_single", "exact_batch",
                     "proposed", "accepted", "seconds1", "seconds2", "seconds3", "output_tps"])
    if args.pair:
        levels = sorted({r["parallel"] for r in read(root / f"{args.pair}-0.jsonl")})
        check(levels, "Empty concurrency sweep")
        writer.writerows(summarize(root, args.pair, None, levels))
        sys.exit(0)
    writer.writerows(summarize(root, "cuda0", 6, (4, 5, 6, 7, 8, 12, 16)))
    for gpu in ("vulkan1", "vulkan0"):
        writer.writerows(summarize(root, gpu, 9, (6, 8, 12, 16)))
