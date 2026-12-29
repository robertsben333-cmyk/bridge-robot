"""lanes.py N < [[block, seed, minutes], ..]: the matrix for bulk boards on slots of their own, C-0 to C-(N-1), so that they never stand in the queue of a test on A- or B-slots.
Since GitHub Pro (29 December 2026) 40 jobs run at once. At most 32 for all large robot runs together, 8 stay free (Xavier, 29 December 2026), so never more than 32 here and fewer beside another run. A job goes to the slot that is free first; the longest are dealt out first, but every slot plays in the order of the list."""
import json, sys
n, W = min(int(sys.argv[1]), 32), json.load(sys.stdin); X = json.load(open('bieden/mass.json')).get('lane', 'C'); T = [0] * n; at = {}
for k in sorted(range(len(W)), key=lambda k: -W[k][2]): s = min(range(n), key=T.__getitem__); T[s] += W[k][2]; at[k] = s
print(max(T), 'minutes', file=sys.stderr); print(json.dumps({'include': [dict(block=b, seed=q, slot=f'{X}-{at[k]}') for k, (b, q, m) in enumerate(W)]}))
