"""Uncontested bidding by both hands: gaps, unused boxes, nodes without a box for a hand"""
import sys, collections, numpy as np, torch; torch.set_num_threads(1)
from engine import *; import system, match
from hand import show
NODE = system.NODE; use = collections.Counter(); left = collections.Counter(); ex = {}; none = collections.Counter(); nx = {}
def nodeof(k): return NODE.get(k, [])
for pos in range(3):
  for vu in (0, 1):
    n = 40000; rng = np.random.default_rng(pos * 2 + vu); H = np.zeros((2, n, 52), np.int8); q = np.argsort(rng.random((n, 52)), 1)
    np.put_along_axis(H[0], q[:, :13], 1, 1); np.put_along_axis(H[1], q[:, 13:26], 1, 1); f = [F(H[0]), F(H[1])]
    x = Rules.ranges(pos + 1, vu); x.update(pos=pos + 1, vu=vu, vt=0, ph=False); A = Auction(0, (0, 0), 0, NODE); stack = [('open', 0, np.arange(n))]
    while stack:
        k, w, idx = stack.pop(); R = nodeof(k)
        if not R or not len(idx): continue
        g = f[w].pick(idx); a = A.first(R, g, x)
        # asks: assume the first ask that fits is used
        for i in np.unique(a):
            m = idx[a == i]
            if i < 0:
                qq = [r for r in R if '?' in r[2]]; done = np.zeros(len(m), bool)
                for r in qq:
                    b = box(f[w].pick(m), r[1], x) & ~done; done |= b; use[(k, r[0], r[1])] += int(b.sum()); stack.append(((r[0] if k == 'open' else k + '-' + r[0]), 1 - w, m[b]))
                if (~done).any(): none[k] += int((~done).sum()); nx[k] = (show(H[w][m[~done][0]]), show(H[1 - w][m[~done][0]]))
                continue
            r = R[i]; use[(k, r[0], r[1])] += len(m)
            if r[3] in ('leftover',) or 'not written' in r[3] or 'second choice' in r[3]: left[(k, r[0], r[3])] += len(m); ex[(k, r[0], r[3])] = show(H[w][m[0]])
            if r[0] != 'P': stack.append(((r[0] if k == 'open' else k + '-' + r[0]), 1 - w, m))
tot = sum(len(v) for v in NODE.values()); un = [(k, c, e) for k, R in NODE.items() for c, e, *_ in R if not use[(k, c, e)] and '(' not in k and 'P:' not in k]
print(tot, 'boxes; never used in 240,000 deals:', len(un)); print(*un[:90], sep='\n')
print('LEFT'); [print(k, v, ex[k]) for k, v in left.most_common(20)]
print('NONE'); [print(k, v, nx[k]) for k, v in none.most_common(45)]
