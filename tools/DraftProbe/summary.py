"""Summarize paired greedy runs and fail on missing or different outputs."""
import json
import sys
from collections import defaultdict

runs = defaultdict(dict)
for line in sys.stdin:
    row = json.loads(line)
    bucket = runs[row['length']]
    if row['prompt'] in bucket:
        sys.exit('Duplicate prompt within a length')
    bucket[row['prompt']] = row
if not runs.get(0) or len(runs) < 2:
    sys.exit('Need baseline and drafted results')
print('proposals  matches  accepted/proposed  accepted/round  decode tok/s  speedup')
failed = False
for k in sorted(runs):
    group = runs[k]
    if group.keys() != runs[0].keys():
        sys.exit(f'Incomplete prompt list for length {k}')
    matches = 0
    for prompt, row in group.items():
        ref = runs[0][prompt]['ids']
        if row['ids'] != ref:
            failed = True
            first = next((i for i, (a,b) in enumerate(zip(ref,row['ids'])) if a != b),
                         min(len(ref), len(row['ids'])))
            print(f'First difference at index {first} for length {k}: {prompt}', file=sys.stderr)
        else:
            matches += 1
    def total(field):
        return sum(r[field] for r in group.values())
    rate = (total('tokens') - len(group)) / total('decode_s')
    if k == 0:
        base = rate
    print(f"{k:9}  {matches:4}/{len(group)}  {total('accepted'):8}/{total('proposed'):<7}"
          f"  {total('accepted') / total('rounds'):14.2f}  {rate:12.2f}  {rate/base:6.2f}x")
sys.exit(int(failed))
