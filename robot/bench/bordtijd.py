"""Hoe lang duurt een heel spel met de robot op alle vier de stoelen (leider, dummy en beide tegenspelers; zonder bieden)?
  python -m bench.bordtijd VARIANT DRADEN SPEL..      klok in seconden, de kaarten zelf komen uit een bewaard spel (nu,vk=0)"""
import os, sys, time
v, d = sys.argv[1], sys.argv[2]; os.environ['OMP_NUM_THREADS'] = d; os.environ['RDD_MSOLVER_THREADS'] = d
import numpy as np, torch; torch.set_num_threads(int(d))
from bench import varianten; from bench.speel import bieding, lees
from robot.player import Board, SEATS, CARDS; from robot.table import deal
P = varianten.speler(v); varianten.warm(P); G = bieding('bench/uit'); D = lees('bench/uit', 'nu,vk=0'); S = []; Z = []
for i in map(int, sys.argv[3:]):
    B = Board(SEATS[i % 4], G[i]['vul'], G[i]['calls'], 'IMPs', 'ben'); H = {SEATS[x]: [CARDS[c] for c in h] for x, h in enumerate(deal(i))}; pl = [D[i]['RB'][1][j:j + 2] for j in range(0, 104, 2)]; du = P.R.PARTNER[B.dec]; se = P.R.history_seats(pl, P.R.LHO[B.dec], B.trump)[0]; P.pool = {}; T = [0., 0., 0.]; m = 0.
    for p in range(52):
        t = time.perf_counter(); w = B.dec if se[p] in (B.dec, du) else se[p]
        if p: P.card(B, {w: H[w], du: H[du]}, pl[:p])
        else: P.lead(B, H[se[0]])
        t = time.perf_counter() - t; T[0 if not p else 1 if w == B.dec else 2] += t; m = max(m, t)
    S.append(sum(T)); Z.append(T); print(f'  spel {i} {B.level}{B.strain}: {sum(T):.1f} s (uitkomst {T[0]:.1f}, leider {T[1]:.1f}, tegenspel {T[2]:.1f}; langste kaart {m:.1f})', flush=True)
print(f'{v}, {d} draden: gemiddeld {np.mean(S):.1f} s per spel, hoogste {max(S):.1f}', flush=True)
