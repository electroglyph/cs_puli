"""Summarize the eight-request G64 v1 verification sweep and check all token IDs."""
import csv
import json
import sys
from pathlib import Path

WIDTHS = (0, 16, 24, 32, 48, 64)
TASKS = ["Copy", "Python", "SQL", "Math", "Explanation", "Description", "Story", "Extraction"]


def summarize(directory):
    for device in ("cuda0", "vulkan1", "vulkan0"):
        reference = None
        for variant, widths in (("stock", WIDTHS), ("graph64", (24, 32, 64))):
            if variant == "graph64" and device != "cuda0":
                continue
            draft_hash = None
            for width in widths:
                path = directory / variant / f"{device}-8-{width}.jsonl"
                with path.open() as stream:
                    bursts = list(map(json.loads, stream))
                if [b["run"] for b in bursts] != [1, 2, 3]:
                    raise ValueError(f"Incomplete runs in {path}")
                proposed = accepted = exact = 0
                times = []
                for b in bursts:
                    results = b["results"]
                    if width and draft_hash is None:
                        draft_hash = b["draft_sha256"]
                    if (not width and b["draft_sha256"] is not None) or (width and not draft_hash):
                        raise ValueError(f"Missing checkpoint in {path}")
                    if (b["backend"].lower() + str(b["device"]) != device or
                            b["draft_sha256"] != (draft_hash if width else None) or
                            (b["rows"], b["parallel"], b["slots"], b["offset"]) != (width, 8, 8, 0) or
                            [r["Name"] for r in results] != TASKS or
                            any(len(r["Ids"]) != 96 or not 0 < r["First"] < r["End"] for r in results) or
                            not 0 <= b["accepted"] <= b["proposed"] or
                            bool(b["proposed"]) != bool(width)):
                        raise ValueError(f"Unexpected burst in {path}")
                    times.append(max(r["End"] for r in results))
                    proposed += b["proposed"]
                    accepted += b["accepted"]
                    ids = [r["Ids"] for r in results]
                    if reference is None:
                        reference = ids
                    exact += sum(x == y for x, y in zip(reference, ids, strict=True))
                # Every decode row either emits a token or checks an unused proposal.
                checks = 24 * 95 + proposed - accepted
                yield [device, variant, width, exact, proposed, accepted, checks,
                       *(round(t, 4) for t in times), round(24 * 96 / sum(times), 2)]


if __name__ == "__main__":
    rows = list(summarize(Path(sys.argv[1])))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["device", "variant", "budget", "exact_of_24", "proposed", "accepted",
                     "decode_rows", "seconds1", "seconds2", "seconds3", "output_tps"])
    writer.writerows(rows)
    if any(r[3] != 24 for r in rows):
        sys.exit("Output differences from first target-only burst")
