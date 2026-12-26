"""Een verandering testen op alleen de standen waar zij iets uitmaakt: de leider kiest door de verandering een andere kaart.

  python -m bench.gericht meet A B MAP K DEEL      (soort 'meting' in opdracht.json; gh/draai.py start dit)
  python -m bench.gericht tel MAP

Uit twee bewaarde wedstrijden (oud en nieuw, tafel RB) komt per spel de eerste andere kaart. Vanaf die stand krijgen de tegenspelers N keer
andere kaarten die bij bieding en spel passen. Op elke verdeling speelt de oude robot zijn kaart uit en de nieuwe robot de zijne, tegen
tegenspelers die double dummy spelen. De telling weegt mee hoe vaak zo'n stand voorkomt.

Is 'nieuw' nooit bewaard, dan loopt de nieuwe robot zelf de spellen van de basis na en vraagt het programma hem bij elke beurt een kaart.

opdracht.json: basis (oud), nieuw (naam van de verandering, bewaard of niet), spelers [oud, nieuw] (anders dezelfde namen), kies 'SA', 'TROEF' of '',
slagen [van, tot], n (verdelingen per stand)."""
import contextlib, glob, io, json, os, sys, time, traceback, zlib
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ['RDD_MSOLVER_THREADS'] = '1'
import numpy as np
HIER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def opdracht(): return {'kies': 'SA', 'slagen': [1, 13], 'n': 12, **json.load(open(os.path.join(HIER, '..', 'opdracht.json')))}
def lees(f):
    D = {}
    for l in open(f):
        try: r = json.loads(l); D[r['i']] = r
        except ValueError: pass
    return D
def standen(O, bod, oud, nieuw, a, b):
    """(spel, kaarten tot de stand, oude kaart, nieuwe kaart) en het aantal spellen waar de stand uit had kunnen komen"""
    X, n = [], 0
    for i in range(a, b):
        g, p, q = bod.get(i), oud.get(i), nieuw.get(i)
        if not g or 'calls' not in g or not p or not q or 'RB' not in p or 'RB' not in q: continue
        c = [c for c in g['calls'] if c not in ('PASS', 'X', 'XX')]
        if not c or (O['kies'] and (O['kies'] == 'SA') != (c[-1][1] == 'N')): continue
        n += 1; x, y = p['RB'][1], q['RB'][1]; k = next((j for j in range(0, min(len(x), len(y)), 2) if x[j:j + 2] != y[j:j + 2]), None)
        if k is not None and O['slagen'][0] <= k // 8 + 1 <= O['slagen'][1]: X.append((i, [x[j:j + 2] for j in range(0, k, 2)], x[k:k + 2], y[k:k + 2]))
    return X, n
def meet(a, b, map_, K, deel):
    import torch; torch.set_num_threads(1)
    import torch.nn.functional as Fn
    from bench import varianten as V
    from robot.player import Board, SEATS, CARDS, CI, FP, dds, imps
    from robot.table import deal
    O = opdracht(); f = open(os.path.join(map_, f'meting.w{deel}.jsonl'), 'a'); bron = os.path.join(HIER, '..', 'prive', 'spellen', O['map']); vn = O.get('spelers') or [O['basis'], O['nieuw']]
    bod, oud, nf = lees(f'{bron}/bod.jsonl'), lees(f"{bron}/{O['basis']}.jsonl"), f"{bron}/{O['nieuw']}.jsonl"; zelf = not os.path.exists(nf)
    X, tot = standen(O, bod, oud, oud if zelf else lees(nf), a, b); X = [] if zelf else X
    if deel == 0: f.write(json.dumps(dict(i=-1, tot=tot, standen=len(X))) + '\n'); f.flush()
    W = [(j, z) for j in range(O['n']) for z in range(len(X))][deel::K]                                # per verdeling eerst alle standen: na de tijd is de telling toch evenwichtig
    with contextlib.redirect_stdout(io.StringIO()): S = [V.speler(v) for v in vn]; [V.warm(P) for P in S]
    P0 = S[0]; geh, verd = {}, {}
    def zaai(P, *k): z = zlib.crc32(repr(k).encode()); P.gen.manual_seed(z); P.rng = np.random.default_rng(z)
    def los(B, H, pl): return dds.solve([FP._position(P0.R, H, B.dec, B.strain, B.trump, pl)])[0]
    def tegen(B, H, pl, mv):
        left = [c for c in H[mv] if c not in pl]; tr = pl[len(pl) // 4 * 4:]; left = [c for c in left if tr and c[0] == tr[0][0]] or left
        if len(left) == 1: return left[0]
        r = los(B, H, pl); g = [c for c in r if r[c] == max(r.values())]
        if len(g) == 1: return g[0]
        du = P0.R.PARTNER[B.dec]; h = P0.look(B, {x: H[x] for x in {mv, du}}, pl, mv)[0]
        with torch.inference_mode(): lp = Fn.log_softmax(P0.hn.pol(h)[0, [CI[c] for c in g]].float(), 0).numpy()
        return g[int(np.argmax(lp))]
    def speel(z, w, B, H, pl, eerste):
        """slagen van de leider: speler w speelt vanaf de stand verder, eerst de kaart 'eerste'"""
        R, P, du, pl = P0.R, S[w], P0.R.PARTNER[B.dec], list(pl); n0 = len(pl)
        while len(pl) < 52:
            _, win, mv = R.history_seats(pl, R.LHO[B.dec], B.trump)
            if mv in (B.dec, du):
                left = [c for c in H[mv] if c not in pl]; tr = pl[len(pl) // 4 * 4:]; left = [c for c in left if tr and c[0] == tr[0][0]] or left; k = (z, w, tuple(pl))
                if len(pl) == n0: c = eerste
                elif len(left) == 1: c = left[0]
                elif k in geh: c = geh[k]
                else:
                    P.pool = {}; zaai(P, k)
                    with contextlib.redirect_stdout(io.StringIO()): c = geh[k] = P.card(B, {B.dec: H[B.dec], du: H[du]}, pl)[0]
            else: c = tegen(B, H, pl, mv)
            pl.append(c)
        return sum(x in (B.dec, du) for x in R.history_seats(pl, R.LHO[B.dec], B.trump)[1])
    def zoek():
        """de eerste stand waar de nieuwe robot afwijkt, voor de spellen van dit proces"""
        for i in [i for i in range(a, b) if standen(O, bod, oud, oud, i, i + 1)[1]][deel::K]:
            g = bod[i]; B = Board(SEATS[i % 4], g['vul'], g['calls'], 'IMPs', 'ben'); d = {SEATS[x]: [CARDS[c] for c in h] for x, h in enumerate(deal(i))}; du = P0.R.PARTNER[B.dec]; x = oud[i]['RB'][1]; x = [x[j:j + 2] for j in range(0, len(x), 2)]; P = S[1]
            for k in range(max(1, 4 * O['slagen'][0] - 4), min(len(x), 4 * O['slagen'][1])):
                pl = x[:k]; mv = P0.R.history_seats(pl, P0.R.LHO[B.dec], B.trump)[2]
                if mv not in (B.dec, du) or len({c for c in d[mv] if c not in pl and (k % 4 == 0 or c[0] == x[k // 4 * 4][0])}) == 1: continue
                P.pool = {}; zaai(P, 'zoek', i, k); H = {B.dec: d[B.dec], du: d[du]}
                try:
                    with contextlib.redirect_stdout(io.StringIO()): c = P.card(B, H, pl)[0]
                    if c != x[k]:                                                                      # alleen echt door de verandering: de oude robot kiest met hetzelfde toeval de oude kaart
                        P0.pool = {}; zaai(P0, 'zoek', i, k)
                        with contextlib.redirect_stdout(io.StringIO()): c0 = P0.card(B, H, pl)[0]
                        if c0 != c: X.append((i, pl, c0, c)); yield from ((j, len(X) - 1) for j in range(O['n'])); break
                except Exception as e: f.write(json.dumps(dict(i=i * 1000 + 999, spel=i, fout=repr(e)[:300])) + '\n')
    for j, z in zoek() if zelf else W:
        i, pl, k0, k1 = X[z]; r = dict(i=i * 1000 + j, spel=i, slag=len(pl) // 4 + 1, kaart=[k0, k1]); t = time.time()
        try:
            g = bod[i]; B = Board(SEATS[i % 4], g['vul'], g['calls'], 'IMPs', 'ben'); d = {SEATS[x]: [CARDS[c] for c in h] for x, h in enumerate(deal(i))}
            if z not in verd:
                du = P0.R.PARTNER[B.dec]; P0.pool = {}; zaai(P0, 'verd', i); lay, w, _ = P0.deals(B, {B.dec: d[B.dec], du: d[du]}, pl, B.dec, 400); w = np.asarray(w, float); q = np.random.default_rng(i).choice(len(lay), O['n'], p=w / w.sum()); verd[z] = [lay[x] for x in q]
            T = [speel(z, w, B, verd[z][j], pl, c) for w, c in ((0, k0), (1, k1))]; r.update(slagen=T, imp=int(imps(B.pts[T[1]] - B.pts[T[0]])), maakt=[int(x >= B.need) for x in T], t=round(time.time() - t, 1))
        except Exception as e: r.update(fout=repr(e)[:300], tb=traceback.format_exc()[-800:])
        f.write(json.dumps(r, default=float) + '\n'); f.flush()
def tel(map_):
    D = {}
    for f in glob.glob(f'{map_}/meting.w*.jsonl'): D.update(lees(f))
    kop = D.pop(-1, None); G = {}; fout = [r for r in D.values() if 'fout' in r]
    for r in D.values():
        if 'imp' in r: G.setdefault(r['spel'], []).append(r)
    m = np.array([np.mean([r['imp'] for r in g]) for g in G.values()]); n = len(m); print(f"{len(D)} uitgespeeld, {len(fout)} fouten{': ' + fout[0]['fout'] if fout else ''}")
    if n < 2 or not kop: return
    kop['standen'] = kop['standen'] or n; d = kop['standen'] / kop['tot']; se = m.std(ddof=1) / n ** .5; mk = np.mean([np.mean([r['maakt'] for r in g], 0) for g in G.values()], 0)
    print(f"{kop['standen']} standen in {kop['tot']} spellen van deze soort ({100 * d:.0f}%)\n  per stand   {m.mean():+.2f} IMP (se {se:.2f}, n {n}); contract gemaakt {100 * mk[0]:.0f}% -> {100 * mk[1]:.0f}%\n  per spel van deze soort   {d * m.mean():+.3f} IMP (se {d * se:.3f})")
    for a, b in ((1, 1), (2, 3), (4, 6), (7, 13)):
        y = np.array([np.mean([r['imp'] for r in g]) for g in G.values() if a <= g[0]['slag'] <= b])
        if len(y) > 1: print(f'  slag {a}-{b}: {y.mean():+.2f} IMP per stand (se {y.std(ddof=1) / len(y) ** .5:.2f}, n {len(y)})')
if __name__ == '__main__':
    sys.path.insert(0, HIER); x = sys.argv[1:]
    if x[0] == 'tel': tel(x[1])
    else: meet(int(x[1]), int(x[2]), x[3], int(x[4]), int(x[5]))
