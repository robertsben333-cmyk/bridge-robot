"""Hoeveel is er met partners seinen hoogstens nog te winnen? Draait op GitHub (soort 'meting', variant 'seinplafond', basis: partijen tegen Ben).
  python -m bench.seinplafond meet A B MAP K DEEL     en     python -m bench.seinplafond tel MAP
Op elke beslissing van de robot in het tegenspel drie keer dezelfde speler: gewoon, met partners echte bezit verklapt in elke kleur waarin partner
al een kleintje speelde (een volmaakt gelezen sein), en met partners hele hand verklapt (en dus ook die van de leider). Alle kaarten gewogen op het echte spel, double dummy, in IMP's. Een vergissing die bij elke
volgende kaart terugkomt telt een keer (per zetel en kleur, het grootste verlies). Boven dit plafond komt beter lezen niet; wat een sein vraagt van de
gever, en wat partner later met ons sein doet, zit er niet in."""
import json, os, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ['RDD_MSOLVER_THREADS'] = '1'
import numpy as np
from bench.speel import bieding, lees
def meet(a, b, m, K, d):
    import torch; from bench import varianten as V; from robot.player import Board, SEATS, CARDS, CI, FP, dds, imps; from robot.table import deal
    torch.set_num_threads(1); a, b, K, d = map(int, (a, b, K, d)); assert b <= 20000, 'toetsspellen'; P = V.speler('n3'); G = bieding(m); D = lees(m, 'oud')
    with open(f'{m}/meting.w{d}.jsonl', 'w') as o:
        for i in range(a + d, b, K):
            if 'BR' not in D.get(i, {}): continue
            try:
                B = Board(SEATS[i % 4], G[i]['vul'], G[i]['calls'], 'IMPs', 'ben'); h = deal(i); H = {SEATS[x]: [CARDS[c] for c in h[x]] for x in range(4)}; pl = [D[i]['BR'][1][j:j + 2] for j in range(0, 104, 2)]; se, win, _ = P.R.history_seats(pl, P.R.LHO[B.dec], B.trump); du = P.R.PARTNER[B.dec]; rows = []; t0 = time.time()
                plek = {CI[c]: B.rel(z) for z, x in H.items() for c in x}; Q = [p for p in range(2, 44) if se[p] not in (B.dec, du)]
                for p, r in zip(Q, dds.solve([FP._position(P.R, H, B.dec, B.strain, B.trump, pl[:p]) for p in Q])):
                    v = se[p]; pa = P.R.PARTNER[v]; kl = {c[0] for c, z in zip(pl[:p], se) if z == pa and CI[c] % 13 >= 5}
                    if max(r.values()) == min(r.values()): continue
                    won = sum(x in (B.dec, du) for x in win[:p // 4]); st = lambda x: B.pts[won + 13 - p // 4 - r[x]]; be = max(r, key=r.get); x = [p, v]
                    for o_ in (None, {c: z for c, z in plek.items() if CARDS[c][0] in kl}, plek):
                        P.orakel = o_; P.pool = {}; P.gen.manual_seed(i * 60 + p); P.rng = np.random.default_rng(i * 60 + p)
                        try: c = P.card(B, {v: H[v], du: H[du]}, pl[:p])[0]
                        finally: P.orakel = None
                        x += [c, int(max(r.values()) - r[c]), int(imps(st(c) - st(be)))]      # punten voor de leider: verlies is positief
                    rows.append(x)
                u = dict(i=i, sa=B.strain == 'N', rows=rows, t=round(time.time() - t0, 1))
            except Exception as e: import traceback; u = dict(i=i, fout=repr(e)[:300], tb=traceback.format_exc()[-600:])
            o.write(json.dumps(u) + '\n'); o.flush()
def verlies(rows, k, j):
    """som over zetel en kleur van het grootste verlies; k: plek van de kaart in de regel, j: 1 slagen, 2 IMP's"""
    g = {}
    for x in rows: q = (x[1], x[k][0]); g[q] = max(g.get(q, 0), x[k + j])
    return sum(g.values())
def tel(m):
    X = list(lees(m, 'meting').values()); f = [x for x in X if 'fout' in x]; X = [x for x in X if 'fout' not in x]
    if f: print(len(f), 'fouten', f[0]['fout'], f[0].get('tb'))
    print(len(X), 'spellen in het tegenspel,', round(np.mean([x['t'] for x in X])), 's per spel; + is winst van verklappen, per spel')
    for k, naam in ((5, 'geseinde kleuren verklapt'), (8, 'hele hand van partner verklapt')):
        print(naam)
        for n, g in (('alles', lambda x: 1), ('sans', lambda x: x['sa']), ('troef', lambda x: not x['sa']), ('even', lambda x: x['i'] % 2 == 0), ('oneven', lambda x: x['i'] % 2)):
            Y = [x for x in X if g(x)]; w = lambda e, j: np.array([(sum(r[2 + j] - r[k + j] for r in x['rows']) if not e else verlies(x['rows'], 2, j) - verlies(x['rows'], k, j)) for x in Y], float); r = [r for x in Y for r in x['rows']]
            print(f'  {n:7s}{len(Y):5d} spellen ' + ' '.join(f'{t} {y.mean():+.3f} (se {y.std(ddof=1) / len(y) ** .5:.3f})' for t, y in (('slagen', w(1, 1)), ('IMP', w(1, 2)), ('slagen elke keer', w(0, 1)), ('IMP elke keer', w(0, 2)))) + f'  andere kaart {np.mean([x[2] != x[k] for x in r]):.0%}  fout gewoon {np.mean([x[3] > 0 for x in r]):.1%} verklapt {np.mean([x[k + 1] > 0 for x in r]):.1%}  ({len(r) / len(Y):.1f} beslissingen per spel)')
if __name__ == '__main__': {'meet': meet, 'tel': tel}[sys.argv[1]](*sys.argv[2:])
