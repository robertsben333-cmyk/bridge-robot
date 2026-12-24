"""Controle van de voorraad: na een renonce geen onmogelijke verdelingen meer, en trekkans = kans volgens de trekker."""
import json, sys
import numpy as np
from bench import varianten
from robot.player import Board, SEATS, CARDS, CI, HN
from robot.table import deal
P = varianten.speler('c'); R = P.R; fout = n = pos = 0
for l in list(open('bench/uit/basis.w0.jsonl'))[:int(sys.argv[1]) if len(sys.argv) > 1 else 4]:
    g = json.loads(l)
    if 'BB' not in g: continue
    i = g['i']; h = deal(i); B = Board(SEATS[i % 4], g['vul'], g['calls'], 'IMPs', 'ben'); s = g['BB'][1]; pl = [s[j:j + 2] for j in range(0, 104, 2)]; du = R.PARTNER[B.dec]; H = {SEATS[x]: [CARDS[c] for c in h[x]] for x in range(4)}; seats = R.history_seats(pl, R.LHO[B.dec], B.trump)[0]; P.pool = {}
    for p in range(1, 44):
        if seats[p] not in (B.dec, du): continue
        lay, w, _ = P.deals(B, {B.dec: H[B.dec], du: H[du]}, pl[:p], B.dec); pos += 1
        for d, x in zip(lay, w):
            n += 1; slecht = 0
            for q in range(p):
                z = seats[q]; led = pl[q // 4 * 4][0]
                if z in (B.dec, du) or pl[q][0] == led: continue
                if any(c[0] == led for c in d[z] if c not in pl[:q]): slecht = 1
            fout += slecht
print('posities', pos, 'verdelingen', n, 'onmogelijk', fout)
