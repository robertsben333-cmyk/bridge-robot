"""Welk kleintje speelt Ben? Rang van de gespeelde kaart onder zijn kleintjes (9 en lager) in de kleur, per situatie."""
import glob, json, random, sys, collections
import numpy as np
from robot.table import deal
from robot.player import Board, SEATS, CI, O
R = O._rdd_play(); C = collections.defaultdict(collections.Counter)
for f in glob.glob('bench/uit/basis.w*.jsonl'):
    for l in open(f):
        g = json.loads(l)
        if 'BB' not in g: continue
        h = deal(g['i']); B = Board(SEATS[g['i'] % 4], g['vul'], g['calls']); s = g['BB'][1]; pl = [s[j:j + 2] for j in range(0, 104, 2)]; se = R.history_seats(pl, R.LHO[B.dec], B.trump)[0]; left = [set(x) for x in h]
        for p in range(48):
            w = SEATS.index(se[p]); c = CI[pl[p]]; k = sorted(x for x in left[w] if x // 13 == c // 13 and x % 13 >= 5); led = CI[pl[p // 4 * 4]] // 13; left[w].discard(c)
            if c % 13 < 5 or len(k) < 2: continue
            rol = 'leider' if w == B.di else 'dummy' if (w - B.di) % 4 == 2 else 'tegen'; sit = 'uitkomst' if p == 0 else 'uit' if p % 4 == 0 else 'bij' if c // 13 == led else 'weg'
            if len(k) in (2, 3, 4): C[rol, sit, len(k)][k.index(c)] += 1
for k in sorted(C): n = sum(C[k].values()); print(k, n, 'hoog->laag', [round(C[k][i] / n, 2) for i in range(k[2])])
