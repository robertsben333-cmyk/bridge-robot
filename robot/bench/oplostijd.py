"""Rekentijd van open kaarten per aantal kaarten in de hand: python -m bench.oplostijd (eigen oplosser tegen DDS, een kern)"""
import os, sys, time
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['RDD_MSOLVER_THREADS'] = '1'
import numpy as np
from robot.player import FP, O, SEATS, CARDS; from rdd import dds, msolver
from robot.table import deal
R = O._rdd_play(); rng = np.random.default_rng(1); L = msolver.pool().libs[0]; import ctypes
lib = dds._load(); lib.SetMaxThreads(ctypes.c_int(1))
def pos(i, p, n, st):
    """n varianten van een spel na p willekeurige legale kaarten: de verborgen handen van oost en west gehusseld"""
    d = {SEATS[x]: [CARDS[c] for c in h] for x, h in enumerate(deal(i))}; pl = []; T = None if st == 'N' else st
    for _ in range(p):
        mv = R.history_seats(pl, 'W', T)[2] if pl else 'W'; l = [c for c in d[mv] if c not in pl]
        if len(pl) % 4: l = [c for c in l if c[0] == pl[len(pl) // 4 * 4][0]] or l
        pl.append(l[int(rng.integers(len(l)))])
    out = []
    for _ in range(n):
        r = [c for s in 'EW' for c in d[s] if c not in pl]; rng.shuffle(r); k = sum(c not in pl for c in d['E']); h = dict(d); h['E'] = [c for c in d['E'] if c in pl] + r[:k]; h['W'] = [c for c in d['W'] if c in pl] + r[k:]; out.append(FP._position(R, h, 'S', st, T, pl))
    return out
for p in (0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44):
    X = [q for i in range(8) for q in pos(i, p, 12, 'NSHDC'[i % 5])]; t = time.perf_counter(); a = [L.position(q, 3) for q in X]; t1 = time.perf_counter(); b1 = [L.position(q, 1) for q in X]; t2 = time.perf_counter()
    os.environ['RDD_SOLVER'] = 'dds'; dds._CACHE.clear(); t3 = time.perf_counter(); b = dds.solve(X, 3); t4 = time.perf_counter(); os.environ.pop('RDD_SOLVER')
    print(f'{13 - p // 4:2d} kaarten: eigen {1e3 * (t1 - t) / len(X):6.2f} ms, alleen beste {1e3 * (t2 - t1) / len(X):6.2f} ms, DDS {1e3 * (t4 - t3) / len(X):6.2f} ms   gelijk {np.mean([x == y for x, y in zip(a, b)]):.2f}', flush=True)
