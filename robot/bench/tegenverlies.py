"""Waar geeft de robot als tegenspeler slagen weg? Draait op GitHub (soort 'meting', variant 'tegenverlies', basis: partijen tegen Ben).
  python -m bench.tegenverlies meet A B MAP K DEEL     en     python -m bench.tegenverlies tel MAP
Per kaart van een tegenspeler het verlies met alle handen open, naast het verlies dat hij zelf verwachtte (logboek van de partij). Het verschil is wat
beter lezen of beter samenspelen kan opleveren; de rest is gokken dat hij goed zag. Ook hoeveel andere kaarten in dezelfde kleur, of alleen een andere kleur, goed was."""
import json, os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ['RDD_MSOLVER_THREADS'] = '1'
import numpy as np
from bench.speel import bieding, lees
def rol(p, c, pl, se, tr, mij, maat):
    """soort beslissing; bij voorspelen ook waar de kleur vandaan komt"""
    if p == 0: return 'uitkomst'
    k = p % 4; led = pl[p - k][0] if k else None
    if k and c[0] != led: return 'introeven' if c[0] == tr else 'afgooien'
    if k: return ('', '2e hand', '3e hand', '4e hand')[k]
    if c[0] == tr: return 'voor: troef'
    wie = [se[q] for q in range(0, p, 4) if pl[q][0] == c[0]]
    return 'voor: nieuwe kleur' if not wie else 'voor: kleur van maat' if wie[0] == maat else 'voor: eigen kleur' if wie[0] == mij else 'voor: kleur van leider'
def meet(a, b, m, K, d):
    from bench import varianten; from robot.player import Board, SEATS, CARDS, FP, dds, imps, O; from robot.table import deal
    a, b, K, d = map(int, (a, b, K, d)); assert b <= 20000, 'toetsspellen'; R = O._rdd_play(); G = bieding(m); D = lees(m, 'oud')
    with open(f'{m}/meting.w{d}.jsonl', 'w') as o:
        for i in range(a + d, b, K):
            if 'BR' not in D.get(i, {}): continue
            try:
                B = Board(SEATS[i % 4], G[i]['vul'], G[i]['calls'], 'IMPs', 'ben'); h = deal(i); H = {SEATS[x]: [CARDS[c] for c in h[x]] for x in range(4)}; pl = [D[i]['BR'][1][j:j + 2] for j in range(0, 104, 2)]; se, win, _ = R.history_seats(pl, R.LHO[B.dec], B.trump); du = R.PARTNER[B.dec]; los = {e[0]: e[1] for e in D[i]['BRl']}; rows = []
                Q = [p for p in range(48) if se[p] not in (B.dec, du)]
                for p, r in zip(Q, dds.solve([FP._position(R, H, B.dec, B.strain, B.trump, pl[:p]) for p in Q])):
                    if len(r) < 2: continue
                    won = sum(x in (B.dec, du) for x in win[:p // 4]); rem = 13 - p // 4; c = pl[p]; be = max(r.values()); f = lambda k: rol(p, k, pl, se, B.trump, se[p], R.PARTNER[se[p]])
                    rows.append([p, be - r[c], int(imps(B.pts[won + rem - r[c]] - B.pts[won + rem - be])), max(los.get(p, 0), 0), f(c), sorted({f(k) for k in r if r[k] == be}), int(any(k[0] == c[0] for k in r if r[k] == be))])
                u = dict(i=i, sa=B.strain == 'N', rows=rows)
            except Exception as e: import traceback; u = dict(i=i, fout=repr(e)[:300], tb=traceback.format_exc()[-600:])
            o.write(json.dumps(u) + '\n'); o.flush()
def tel(m):
    X = list(lees(m, 'meting').values()); f = [x for x in X if 'fout' in x]; X = [x for x in X if 'fout' not in x]
    if f: print(len(f), 'fouten', f[0]['fout'], f[0]['tb'])
    for sa in (True, False):
        Y = [x for x in X if x['sa'] == sa]; n = len(Y); print(('SANS' if sa else 'TROEF'), n, 'spellen; per spel: echt verlies in slagen, zelf verwacht, IMP; beslissingen')
        def rij(naam, w):
            z = np.array([[sum(r[k] for r in x['rows'] if w(r)) for k in (1, 3, 2)] + [sum(1 for r in x['rows'] if w(r))] for x in Y], float); v = z[:, 0] - z[:, 1]; print(f'  {naam:26s} {z[:, 0].mean():.3f}  {z[:, 1].mean():.3f}  verschil {v.mean():+.3f} (se {v.std(ddof=1) / n ** .5:.3f})  IMP {z[:, 2].mean():.3f} (se {z[:, 2].std(ddof=1) / n ** .5:.3f})  {z[:, 3].mean():.1f}')
        rij('alles', lambda r: True)
        for t in ((0, 1), (1, 4), (4, 12), (12, 24), (24, 36), (36, 48)): rij(f'kaart {t[0] + 1}-{t[1]}', lambda r: t[0] <= r[0] < t[1])
        for s in sorted({r[4] for x in Y for r in x['rows']}): rij(s, lambda r: r[4] == s)
        rij('goed was: zelfde kleur', lambda r: r[1] > 0 and r[6]); rij('goed was: andere kleur', lambda r: r[1] > 0 and not r[6]); P = {}
        for x in Y:
            for r in x['rows']:
                if r[1] > 0:
                    for g in r[5] if r[4] not in r[5] else ['(zelfde soort)']: q = P.setdefault((r[4], g), [0, 0]); q[0] += 1; q[1] += r[2]
        print('  gespeeld -> wat goed was: keer, IMP samen'); [print(f'    {a} -> {b}: {k}, {v}') for (a, b), (k, v) in sorted(P.items(), key=lambda t: -t[1][1])[:16]]
if __name__ == '__main__': {'meet': meet, 'tel': tel}[sys.argv[1]](*sys.argv[2:])
