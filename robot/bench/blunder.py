"""Leert een tegenspeler iets van 'Ben gooit als leider zelden slagen weg'? Draait op GitHub (soort 'meting', variant 'blunder', basis: partijen tegen Ben).
  python -m bench.blunder meet A B MAP K DEEL     en     python -m bench.blunder tel MAP
Winst in nats op de echte verdeling, op momenten dat de robot in het tegenspel aan zet was: log L(echt) - log gemiddelde L over zijn eigen verdelingen."""
import json, os, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ['RDD_MSOLVER_THREADS'] = '1'
import numpy as np
from bench.speel import bieding, lees
BETA = (.4, .75, 1.5)
def meet(a, b, m, K, d):
    import torch; from bench import varianten as V; from robot.player import Board, SEATS, CARDS, CI; from robot.table import deal
    torch.set_num_threads(1); a, b, K, d = map(int, (a, b, K, d)); P = V.speler('n2'); G = bieding(m); D = lees(m, 'oud')
    with open(f'{m}/meting.w{d}.jsonl', 'w') as o:
        for i in range(a + d, b, K):
            if 'BR' not in D.get(i, {}): continue
            try:
                B = Board(SEATS[i % 4], G[i]['vul'], G[i]['calls'], 'IMPs', 'ben'); h = deal(i); H = {SEATS[x]: [CARDS[c] for c in h[x]] for x in range(4)}; pl = [D[i]['BR'][1][j:j + 2] for j in range(0, 104, 2)]; se = P.R.history_seats(pl, P.R.LHO[B.dec], B.trump)[0]; du = P.R.PARTNER[B.dec]; echt = np.zeros((1, 52), np.int8); rows = []; rng = np.random.default_rng(i)
                for x in range(4): echt[0, h[x]] = (x - B.di) % 4
                ps = [p for p in range(3, 40) if se[p] not in (B.dec, du)]
                for p in map(int, sorted(rng.choice(ps, min(4, len(ps)), replace=False))):
                    v = se[p]; P.pool = {}; P.gen.manual_seed(i * 60 + p); P.rng = np.random.default_rng(i * 60 + p); lay, w, _ = P.deals(B, {v: H[v], du: H[du]}, pl[:p], v, 160); own = np.zeros((len(lay), 52), np.int8)
                    for j, l in enumerate(lay):
                        for z, cs in l.items(): own[j, [CI[c] for c in cs]] = B.rel(z)
                    pc = [CI[c] for c in pl[:p]]; A = np.concatenate([echt, own]); t = time.time(); r = [p, B.strain == 'N']; T = None
                    for be in BETA:
                        x = P.wg.blunder(B, A, pc, be); T = T or time.time() - t; y = np.log(w) + x[1:]; k = y.max(); q = np.exp(y - k); r += [float(x[0] - k - np.log(q.sum())), float(q.sum() ** 2 / (q ** 2).sum() * (w ** 2).sum())]
                    rows.append(r + [T])
                u = dict(i=i, rows=rows)
            except Exception as e: import traceback; u = dict(i=i, fout=repr(e)[:300], tb=traceback.format_exc()[-600:])
            o.write(json.dumps(u) + '\n'); o.flush()
def tel(m):
    X = [x for x in lees(m, 'meting').values()]; f = [x for x in X if 'fout' in x]; X = [x for x in X if 'fout' not in x and x['rows']]
    if f: print(f[0]['fout'], f[0].get('tb'))
    for n, g in (('alles', lambda i, r: 1), ('even', lambda i, r: i % 2 == 0), ('oneven', lambda i, r: i % 2), ('sans', lambda i, r: r[1]), ('troef', lambda i, r: not r[1]), ('slag 1-3', lambda i, r: r[0] < 12), ('slag 4-6', lambda i, r: 12 <= r[0] < 24), ('slag 7+', lambda i, r: r[0] >= 24)):
        Y = [np.mean([r[2:9] for r in x['rows'] if g(x['i'], r)], 0) for x in X if any(g(x['i'], r) for r in x['rows'])]
        if len(Y) < 2: continue
        Y = np.array(Y); s = Y.std(0, ddof=1) / len(Y) ** .5
        print(f'{n:9s} {len(Y)} spellen  ' + '  '.join(f'beta {b}: {Y[:, 2 * j].mean():+.3f} (se {s[2 * j]:.3f}), aandeel {Y[:, 2 * j + 1].mean():.2f}' for j, b in enumerate(BETA)) + f'  rekentijd {Y[:, 6].mean():.2f} s')
if __name__ == '__main__': {'meet': meet, 'tel': tel}[sys.argv[1]](*sys.argv[2:])
