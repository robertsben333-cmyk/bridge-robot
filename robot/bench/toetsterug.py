"""De stand per kaart uit de standen erna is gelijk aan rechtstreeks oplossen."""
import json
from robot.player import *
from robot.table import deal
P = Player(n=12, nv=0); R = P.R; n = 0
for l in list(open('bench/uit/basis.w1.jsonl'))[:4]:
    g = json.loads(l)
    if 'BB' not in g: continue
    h = deal(g['i']); H = {SEATS[x]: [CARDS[c] for c in h[x]] for x in range(4)}; B = Board(SEATS[g['i'] % 4], g['vul'], g['calls']); q = g['BB'][1]; pl = [q[j:j + 2] for j in range(0, 104, 2)]
    for p in range(4, 51):
        mv = R.history_seats(pl[:p], R.LHO[B.dec], B.trump)[2]; left = [c for c in H[mv] if c not in pl[:p]]
        if p % 4: left = [c for c in left if c[0] == pl[p // 4 * 4][0]] or left
        a = dds.solve([FP._position(R, H, B.dec, B.strain, B.trump, pl[:p])])[0]; b = P.terug(B, dds.solve([FP._position(R, H, B.dec, B.strain, B.trump, pl[:p] + [c]) for c in left]), 1, left, pl[:p], mv, 13 - p // 4)[0]; assert {c: a[c] for c in left} == b, (g['i'], p, a, b); n += 1
print('gelijk op', n, 'standen')
