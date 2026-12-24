"""Wat levert een uitkomst op in het volle spel, naast double dummy? Draait op GitHub (soort 'meting', variant 'uitkomstwaarde', basis: partijen tegen Ben).
  python -m bench.uitkomstwaarde meet A B MAP K DEEL     en     python -m bench.uitkomstwaarde tel MAP
Per tafel de gekozen uitkomst, de slagen van de leider double dummy na elke uitkomst, en de slagen die hij echt maakte. BR: de robot komt uit en Ben
speelt af; RB: Ben komt uit en de robot speelt af. Het verschil per soort uitkomst zegt welke uitkomst een echte leider meer of minder oplevert dan double dummy denkt."""
import json, os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ['RDD_MSOLVER_THREADS'] = '1'
import numpy as np
from bench.speel import bieding, lees
def soort(c, hand, tr):
    """soort uitkomst uit de hand van de uitkomer: rij, hoog, onder een honneur, van niets, kort"""
    k = sorted('AKQJT98765432'.index(x[1]) for x in hand if x[0] == c[0]); r = 'AKQJT98765432'.index(c[1])
    if c[0] == tr: return 'troef'
    if len(k) == 1: return 'singleton'
    if len(k) == 2: return 'doubleton hoog' if k[0] <= 3 else 'doubleton klein'
    if r <= 4 and r + 1 in k: return 'top van rij' if r + 2 in k or r + 3 in k else 'top van twee'
    if r <= 3: return 'losse honneur'
    if r == 4 and k[0] < 4: return 'tien onder honneur'
    return {0: 'onder aas', 1: 'onder heer', 2: 'onder vrouw', 3: 'onder boer'}.get(k[0], 'van niets')
def meet(a, b, m, K, d):
    from bench import varianten; from robot.player import Board, SEATS, CARDS, FP, dds, O; from robot.table import deal
    a, b, K, d = map(int, (a, b, K, d)); assert b <= 20000, 'toetsspellen'; R = O._rdd_play(); G = bieding(m); D = lees(m, 'oud')
    with open(f'{m}/meting.w{d}.jsonl', 'w') as o:
        for i in range(a + d, b, K):
            if 'BR' not in D.get(i, {}): continue
            try:
                B = Board(SEATS[i % 4], G[i]['vul'], G[i]['calls'], 'IMPs', 'ben'); h = deal(i); H = {SEATS[x]: [CARDS[c] for c in h[x]] for x in range(4)}; l = R.LHO[B.dec]; r = dds.solve([FP._position(R, H, B.dec, B.strain, B.trump, [])])[0]
                u = dict(i=i, st=B.strain, need=int(B.need), hand=''.join(H[l]), dd={c: 13 - int(v) for c, v in r.items()}, **{t: [D[i][t][1][:2], int(D[i][t][0]), soort(D[i][t][1][:2], H[l], B.trump)] for t in ('RB', 'BR')})
            except Exception as e: import traceback; u = dict(i=i, fout=repr(e)[:300], tb=traceback.format_exc()[-600:])
            o.write(json.dumps(u) + '\n'); o.flush()
def tel(m):
    X = list(lees(m, 'meting').values()); f = [x for x in X if 'fout' in x]; X = [x for x in X if 'fout' not in x]
    if f: print(len(f), 'fouten', f[0]['fout'], f[0]['tb'])
    g = lambda z: f'{np.mean(z):+.3f} (se {np.std(z, ddof=1) / len(z) ** .5:.3f})' if len(z) > 1 else '-'
    for sa in (True, False):
        Y = [x for x in X if (x['st'] == 'N') == sa]; print('SANS' if sa else 'TROEF', len(Y))
        v = {t: [x['dd'][x[t][0]] - min(x['dd'].values()) for x in Y] for t in ('BR', 'RB')}; print('  uitkomst kost double dummy: robot', g(v['BR']), ' Ben', g(v['RB']), ' robot min Ben', g(np.subtract(v['BR'], v['RB'])), ' zelfde kaart', round(np.mean([x['BR'][0] == x['RB'][0] for x in Y]), 2))
        for s in sorted({x[t][2] for x in Y for t in ('BR', 'RB')}):
            print(f'  {s:20s} slagen leider boven double dummy', *(f"{n} {g([x[t][1] - x['dd'][x[t][0]] for x in Y if x[t][2] == s])} n {sum(x[t][2] == s for x in Y)}   " for n, t in (('robot komt uit', 'BR'), ('Ben komt uit', 'RB'))))
if __name__ == '__main__': {'meet': meet, 'tel': tel}[sys.argv[1]](*sys.argv[2:])
