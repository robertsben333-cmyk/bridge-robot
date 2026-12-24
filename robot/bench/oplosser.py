"""Onze double-dummy-oplosser (msolver) naast ddfast, een kern, op stapels verdelingen zoals de robot ze vraagt. Draait via .github/workflows/oplosser.yml.
Per stand 96 verdelingen met dezelfde eigen hand en dummy, alle legale kaarten (solutions 3); de uitkomsten moeten per kaart gelijk zijn."""
import os, time
import numpy as np
from rdd import dds, msolver
import ddfast.dds3 as D
SE, SU, RK, ST = 'NESW', 'SHDC', 'AKQJT98765432', 'SHDCN'; K = [s + r for s in SU for r in RK]
print(D.solve_board_pbn.__doc__); print(D.solve_boards_pbn.__doc__); print(D.init.__doc__); t = time.time(); D.init(); print(f'tabellen {time.time() - t:.0f} s'); rng = np.random.default_rng(7); assert dds.backend() == 'macroxue'
def hoog(c, tr, led): return (c[0] == tr, c[0] == led, -RK.index(c[1]))
def standen(p, n, st):
    """n verdelingen na p willekeurige legale kaarten; oost en west gehusseld binnen wat er nog verborgen is"""
    x = rng.permutation(52); H = {s: {K[c] for c in x[i * 13:i * 13 + 13]} for i, s in enumerate(SE)}; w = 3; tr = []
    for _ in range(p):
        s = SE[(w + len(tr)) % 4]; l = sorted(H[s]); l = [c for c in l if tr and c[0] == tr[0][0]] or l; c = l[int(rng.integers(len(l)))]; H[s].discard(c); tr.append(c)
        if len(tr) == 4: w = (w + max(range(4), key=lambda k: hoog(tr[k], st, tr[0][0]))) % 4; tr = []
    out = []; r = sorted(H['E'] | H['W'])
    for _ in range(n): q = [r[i] for i in rng.permutation(len(r))]; h = {**H, 'E': set(q[:len(H['E'])]), 'W': set(q[len(H['E']):])}; out.append(dict(remain={s: sorted(h[s]) for s in SE}, strain=st, first=SE[w], trick=list(tr)))
    return out
pbn = lambda p: 'N:' + ' '.join('.'.join(''.join(r for r in RK if s + r in p['remain'][z]) for s in SU) for z in SE)
def lees(r):
    u = {}
    for k in range(r['cards']):
        s = SU[r['suit'][k]]; u[s + RK[14 - r['rank'][k]]] = r['score'][k]; e = r['equals'][k]
        while e: b = e & -e; u[s + RK[14 - (b.bit_length() - 1)]] = r['score'][k]; e ^= b
    return u
getoond = False
for p in (0, 4, 6, 8, 11, 12, 16, 20, 24, 28, 32, 36, 40):
    T = [0., 0.]; fout = n = 0
    for st in 'NNSHDC':
        X = standen(p, 96, st); t = time.perf_counter(); a = msolver.solve(X, 3); T[0] += time.perf_counter() - t; tr = X[0]['trick']; kw = dict(trump=ST.index(st), first=SE.index(X[0]['first']), solutions=3)
        if tr: kw.update(current_trick_suit=[SU.index(c[0]) for c in tr] + [0] * (3 - len(tr)), current_trick_rank=[14 - RK.index(c[1]) for c in tr] + [0] * (3 - len(tr)))
        P = [pbn(q) for q in X]; t = time.perf_counter()
        try: b = D.solve_boards_pbn(P, max_threads=1, **kw)
        except TypeError as e: print(p, 'aanroep klopt niet:', str(e)[:900]); break
        T[1] += time.perf_counter() - t
        if not getoond: print(b[0]); getoond = True
        b = [lees(q) for q in b]; n += len(X); fout += sum(x != y for x, y in zip(a, b))
    else: print(f'na {p:2d} kaarten: wij {1e3 * T[0] / n:7.3f} ms, ddfast {1e3 * T[1] / n:7.3f} ms, {T[0] / T[1]:.2f} keer zo snel, anders {fout} van {n}', flush=True)
