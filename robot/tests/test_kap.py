"""Vkaart op de kap zwaarste verdelingen (kaart_kap) naast het volle oordeel. python -m tests.test_kap"""
import time
import numpy as np, torch
torch.set_num_threads(1)
from bench import varianten; from bench.speel import bieding, lees
from robot.player import Board, SEATS, CARDS; from robot.table import deal
def zelfde(P, n=2):
    """met alle verdelingen in de kap (N = kap) moet kaart_kap precies het gewone oordeel geven"""
    G = bieding('bench/uit'); D = lees('bench/uit', 'nu,vk=0'); gelijk = tot = 0; tijd = [0., 0.]; maxd = 0.
    for i in list(sorted(D))[:n]:
        B = Board(SEATS[i % 4], G[i]['vul'], G[i]['calls'], 'IMPs', 'ben'); H = {SEATS[x]: [CARDS[c] for c in h] for x, h in enumerate(deal(i))}; pl = [D[i]['RB'][1][j:j + 2] for j in range(0, 104, 2)]; du = P.R.PARTNER[B.dec]; se = P.R.history_seats(pl, P.R.LHO[B.dec], B.trump)[0]
        for p in (1, 2, 6, 10, 14, 18, 22, 26):
            v = B.dec if se[p] in (B.dec, du) else se[p]; hands = {v: H[v], du: H[du]}; P.kap = 0; P.pool = {}; lay, w, h = P.deals(B, hands, pl[:p], v, P.nv); oud = P.deals; P.deals = lambda *a, **k: (lay, w, h)
            try:
                r = []
                for kap in (0, len(lay) - 1):
                    P.kap = kap; nk, P.nk = P.nk, 10 ** 6; t = time.time(); c, f = P.card(B, hands, pl[:p]); P.nk = nk; tijd[kap > 0] += time.time() - t; r.append((c, f))
                if 'options' not in r[0][1] or 'kap' not in r[1][1]: continue
                a, b = ({o['card']: o['total'] for o in x[1]['options']} for x in r); tot += 1; gelijk += r[0][0] == r[1][0]; maxd = max(maxd, max(abs(a[c] - b[c]) for c in a))
            finally: del P.deals; P.kap = 0
    print(f'{tot} beslissingen, zelfde kaart {gelijk}, grootste verschil in oordeel {maxd:.3f}'); assert tot >= 4 and maxd < .1
if __name__ == '__main__': P = varianten.speler("nu,kapv=1"); varianten.warm(P); zelfde(P); print('KAP OK')
