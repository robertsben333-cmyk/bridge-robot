"""Waar geeft de robot als leider slagen weg, in SA en in troef apart? Draait op GitHub (soort 'meting', variant 'leiderverlies', basis: partijen tegen Ben).
  python -m bench.leiderverlies meet A B MAP K DEEL     en     python -m bench.leiderverlies tel MAP
Per kaart van de leider het verlies met alle handen open, naast het verlies dat hij zelf verwachtte (het logboek van de partij, 'los'). Is het echte
verlies niet groter dan het verwachte, dan was het een gok die hij goed zag; het verschil is wat een beter plan of beter lezen kan opleveren.
Daarbij de telling die spelers leren: vaste slagen in SA, verliezers in troef, en het soort kaart."""
import json, os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ['RDD_MSOLVER_THREADS'] = '1'
import numpy as np
from bench.speel import bieding, lees
RK = 'AKQJT98765432'
def vast(x, y, weg):
    """vaste slagen in SA zonder een slag af te geven: per kleur de aaneengesloten hoogste kaarten, hoogstens de lengte van de langste hand"""
    n = 0
    for s in 'SHDC':
        k = [r for r in RK if s + r not in weg]; t = 0
        while t < len(k) and s + k[t] in x + y: t += 1
        n += min(t, max(sum(c[0] == s for c in x), sum(c[0] == s for c in y)))
    return n
def verliezers(x, y, weg, tr):
    """verliezers vanuit de hand met de langste troef: per kleur de eerste drie rondes min de hoogste drie die wij samen hebben"""
    h, o = (x, y) if sum(c[0] == tr for c in x) >= sum(c[0] == tr for c in y) else (y, x); n = 0
    for s in 'SHDC': l = min(3, sum(c[0] == s for c in h)); k = [r for r in RK if s + r not in weg][:l]; n += sum(s + r not in h + o for r in k)
    return n
def soort(c, x, y, weg, tr, slag):
    if slag: return ('troeven' if c[0] == tr else 'afgooien') if c[0] != slag[0][0] else 'bijspelen'
    hoog = next(r for r in RK if c[0] + r not in weg); top = c[0] + hoog
    return 'troef spelen' if c[0] == tr else 'vaste slag innen' if c == top else 'naar vaste slag' if top in x + y else 'kleur ontwikkelen'
def meet(a, b, m, K, d):
    from bench import varianten; from robot.player import Board, SEATS, CARDS, FP, dds, imps, O; from robot.table import deal
    a, b, K, d = map(int, (a, b, K, d)); assert b <= 20000, 'toetsspellen'; R = O._rdd_play(); G = bieding(m); D = lees(m, 'oud')
    with open(f'{m}/meting.w{d}.jsonl', 'w') as o:
        for i in range(a + d, b, K):
            if 'RB' not in D.get(i, {}): continue
            try:
                B = Board(SEATS[i % 4], G[i]['vul'], G[i]['calls'], 'IMPs', 'ben'); h = deal(i); H = {SEATS[x]: [CARDS[c] for c in h[x]] for x in range(4)}; pl = [D[i]['RB'][1][j:j + 2] for j in range(0, 104, 2)]; se, win, _ = R.history_seats(pl, R.LHO[B.dec], B.trump); du = R.PARTNER[B.dec]; los = {e[0]: e[1] for e in D[i]['RBl']}; rows = []
                Q = [p for p in range(1, 48) if se[p] in (B.dec, du)]
                for p, r in zip(Q, dds.solve([FP._position(R, H, B.dec, B.strain, B.trump, pl[:p]) for p in Q])):
                    if len(r) < 2: continue
                    won = sum(x in (B.dec, du) for x in win[:p // 4]); weg = set(pl[:p]); x, y = ([c for c in H[z] if c not in weg] for z in (B.dec, du)); c = pl[p]; be = max(r.values()); f = lambda k: soort(k, x, y, weg, B.trump, pl[p // 4 * 4:p])
                    rows.append([p, be - r[c], int(imps(B.pts[won + be] - B.pts[won + r[c]])), max(los.get(p, 0), 0), f(c), sorted({f(k) for k in r if r[k] == be}), B.need - won - (vast(x, y, weg) if B.strain == 'N' else 0), verliezers(x, y, weg, B.trump) if B.trump else -1])
                u = dict(i=i, sa=B.strain == 'N', rows=rows, gemaakt=D[i]['RB'][0] >= B.need)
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
        for t in ((0, 4), (4, 12), (12, 24), (24, 36), (36, 48)): rij(f'slag {t[0] // 4 + 1}-{t[1] // 4}', lambda r: t[0] <= r[0] < t[1])
        for s in sorted({r[4] for x in Y for r in x['rows']}): rij(s, lambda r: r[4] == s)
        for lo, hi in ((-20, 0), (1, 1), (2, 2), (3, 20)) if sa else ((0, 2), (3, 3), (4, 4), (5, 20)): rij(f"{'slagen tekort' if sa else 'verliezers'} {lo}..{hi}", lambda r: lo <= r[6 if sa else 7] <= hi)
        P = {}
        for x in Y:
            for r in x['rows']:
                if r[1] > 0:
                    for g in r[5] if r[4] not in r[5] else ['(zelfde soort)']: q = P.setdefault((r[4], g), [0, 0]); q[0] += 1; q[1] += r[2]
        print('  gespeeld -> wat goed was: keer, IMP samen'); [print(f'    {a} -> {b}: {k}, {v}') for (a, b), (k, v) in sorted(P.items(), key=lambda t: -t[1][1])[:14]]
if __name__ == '__main__': {'meet': meet, 'tel': tel}[sys.argv[1]](*sys.argv[2:])
