"""Hoe goed kent de robot de verborgen handen als er mensen aan tafel zitten? In nats op de echte verdeling, op vugraph.

  soort 'meting', variant 'leesmens', map 'vugraph': tafels A..B (alleen de oefenhelft, onder 879)
Per lezing de log-kans op de echte handen min die van HandNet zelf, met de normering uit M trekkingen van HandNet.
  afspraak   HandNet plus onze afspraken voor partner (zo speelt n2 nu; deze partners spelen ze niet)
  weeg K     HandNet na de uitkomst, daarna elke kaart gewogen met macht K (Player(bm=1, kbm=K))"""
import json, os, sys, time, traceback
import numpy as np
M, PLY, MACHT = 384, (4, 8, 12, 16, 20, 24, 28), (.5, .75, 1.)
def meet(a, b, m, K, d):
    os.environ['RDD_MSOLVER_THREADS'] = '1'; import torch; torch.set_num_threads(1); a, b, K, d = int(a), int(b), int(K), int(d); assert b <= 879, 'toetshelft'
    from bench import varianten; from robot.player import Board, SEATS, SU, CI, HN; P = varianten.speler('n3'); torch.set_grad_enabled(False); g = torch.Generator()
    T = [json.loads(l) for l in open('../prive/spellen/vugraph/tafels.jsonl')][a:b][d::K]; f = open(f'{m}/meting.w{d}.jsonl', 'w')
    for t in T:
        try:
            B = Board(t['dealer'], t['vul'], t['calls'], 'IMPs', 'mens'); H = {z: [SU[j] + y for j, s in enumerate(x.split('.')) for y in s] for z, x in zip(SEATS, t['deal'][2:].split(' '))}; pl = [t['kaarten'][j:j + 2] for j in range(0, len(t['kaarten']), 2)]; du = P.R.PARTNER[B.dec]; echt = np.zeros((1, 52), np.int8); rows = []; t0 = time.time()
            for z, x in H.items(): echt[0, [CI[c] for c in x]] = B.rel(z)
            for p in PLY:
                if p > len(pl): break
                hist = pl[:p]; pc = [CI[c] for c in hist]; ps = [SEATS.index(x) for x in P.R.history_seats(hist, P.R.LHO[B.dec], B.trump)[0]]
                for V in SEATS:
                    if V == du: continue
                    hv = {V: H[V], du: H[du]}; g.manual_seed(t['i'] * 1000 + p * 4 + SEATS.index(V)); h, k, cnt, kn = P.look(B, hv, hist, V); new, q = HN.sample(P.hn, h, k, cnt, M, g); q = q.numpy().astype(float)
                    for c, r in kn.items(): new[:, c] = r
                    lp = float(P.logp(h, k, cnt, echt)[0]); rz = [r for r in (0, 1, 3) if r != B.rel(V)]; u = {}
                    def zet(naam, x, y):                              # x, y: log-gewicht van de trekkingen en van de echte verdeling, gedeeld door HandNets kans
                        z = np.exp(x - x.max()); u[naam] = [round(float(y - np.log(z.mean()) - x.max()), 3), round(float(z.sum() ** 2 / (z * z).sum() / M), 3)]
                    w = P.wie(B, V); zet('afspraak', P.lz.corr(B, new, pc, ps, w), P.lz.corr(B, echt, pc, ps, w)[0]); W = lambda o: P.wg.kaart(B, o, pc, ps, rz) - P.wg.kaart(B, o, pc[:1], ps[:1], rz)
                    b0, b1, k0, k1 = P.begin(B, new, hv, hist, V) - q, P.begin(B, echt, hv, hist, V)[0] - lp, W(new), W(echt)[0]
                    for kt in MACHT: zet(f'weeg {kt}', b0 + kt * k0, b1 + kt * k1)
                    rows.append([p, 'leider' if V == B.dec else 'tegen', round(lp, 3), u])
            r = dict(i=t['i'], deal=t['deal'], sa=B.strain == 'N', rows=rows, t=round(time.time() - t0, 1))
        except Exception as e: r = dict(i=t['i'], fout=repr(e)[:300], tb=traceback.format_exc()[-800:])
        f.write(json.dumps(r) + '\n'); f.flush()
def tel(m):
    from bench.speel import lees
    A = lees(m, 'meting'); f = [r for r in A.values() if 'fout' in r]; R = [r for r in A.values() if r.get('rows')]; print(len(R), 'tafels,', len(f), 'fouten', f[0]['tb'] if f else ''); U = sorted({r['deal'] for r in R})
    for naam in R[0]['rows'][0][3]:
        for rol in ('leider', 'tegen'):
            for sa in (True, False):
                S = [(U.index(r['deal']), x) for r in R if r['sa'] == sa for x in r['rows'] if x[1] == rol]; y = np.array([x[3][naam][0] for _, x in S]); g = np.array([j for j, _ in S]); d = y - y.mean(); se = (np.bincount(g, d, len(U)) ** 2).sum() ** .5 / len(y)
                print(f"{naam:10s} {rol:7s}{'sans ' if sa else 'troef'} {y.mean():+.3f} nats (se {se:.3f})  ess {np.mean([x[3][naam][1] for _, x in S]):.2f}  per ply", {p: round(float(np.mean([x[3][naam][0] for _, x in S if x[0] == p])), 2) for p in PLY})
if __name__ == '__main__': {'meet': meet, 'tel': tel}[sys.argv[1]](*sys.argv[2:])
