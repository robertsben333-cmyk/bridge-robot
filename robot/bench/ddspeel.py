"""Wie geeft waar slagen weg, per tegenstander: python -m bench.ddspeel MAP VARIANT.."""
import collections, sys
import numpy as np
from bench.ddverlies import losses
from bench.speel import lees
from robot.player import Board, SEATS
from robot.table import deal
m, *V = sys.argv[1:]; G = {**lees(m, 'bod'), **lees(m, 'basis')}
for v in V:
    A = collections.defaultdict(list)
    for i, r in lees(m, v).items():
        if 'fout' in r: continue
        g = G[i]; B = Board(SEATS[i % 4], g['vul'], g['calls']); h = deal(i)
        for k in ('BB', 'RB', 'BR'):
            q = r if k in r else g
            if k not in q: continue
            c = [q[k][1][j:j + 2] for j in range(0, 104, 2)]; t = collections.Counter()
            for p, w, x in losses(B, h, c): t['leider' if w in (B.dec, SEATS[(B.di + 2) % 4]) else 'uitkomst' if p == 0 else 'tegen'] += x
            for rol in ('leider', 'uitkomst', 'tegen'): A[rol, *(('robot' if x == 'R' else 'ben') for x in (k if rol == 'leider' else k[::-1]))].append(t[rol])
    print(v)
    for (rol, wie, teg), x in sorted(A.items()): print(f'  {rol:9s}{wie:6s} tegen {teg:6s} {np.mean(x):.3f} (se {np.std(x) / len(x) ** .5:.3f}, n {len(x)})')
