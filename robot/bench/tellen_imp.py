"""Twee manieren om IMP's te tellen op dezelfde beslissingen en dezelfde verdelingen (imp in robot/player.py).

  python -m bench.tellen_imp maak A B MAP K DEEL     MAP met bod.jsonl en de bewaarde spellen (n5.jsonl of n4.jsonl); uitvoer MAP/uit/w*.pkl
  python -m bench.tellen_imp tel MAP

Langs elk bewaard spel kiest de robot opnieuw bij elke beurt die hij toen had. De verdelingen worden een keer getrokken en een keer berekend; daarna
kiest elke manier van tellen haar kaart. Een verschil komt dus nooit door ander toeval. Oordeel: slagen op de echte kaarten na elke kaart (double dummy)."""
import contextlib, glob, io, json, os, pickle, sys, time, traceback, zlib
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ['RDD_MSOLVER_THREADS'] = '1'
import numpy as np
HIER = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); BASIS = 'n4'
def lees(f):
    D = {}
    for l in open(f):
        try: r = json.loads(l); D[r['i']] = r
        except ValueError: pass
    return D
def per_paar(J, n=2):
    """de spellen in J, elke n in een eigen kindproces: de tabellen van de netten groeien met elk spel en gaan zo weer weg"""
    import gc; gc.collect(); gc.freeze()
    for s in range(0, len(J), n):
        pid = os.fork()
        if not pid:
            rc = 1
            try: import signal; signal.alarm(1200); from rdd import msolver; msolver._pool = None; yield from J[s:s + n]; rc = 0
            except BaseException: traceback.print_exc()
            finally: sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
        os.waitpid(pid, 0)
def maak(a, b, map_, K, deel):
    import torch; torch.set_num_threads(1)
    from bench import varianten as V
    from robot import player as PL
    from robot.player import Board, SEATS, CARDS, CI, FP, dds, vk4, api, Fn
    from robot.poort import kenmerken
    from robot.table import deal
    with contextlib.redirect_stdout(io.StringIO()): P = V.speler('n5'); V.warm(P)
    R = P.R; vast = {}
    def drie(B, sign, gr, h, hands, played, mover, x0, f, lam=None):
        """kaart per manier van tellen; f(manier) -> (oordeel, sl, poort open)"""
        uit = []
        for m in (0, 1, 2):
            P.imp = m; U, P.sl, o = f(); c, info = P.choose(B, sign, gr, U, h, dict(x0), lam); c = P.signaal(B, c, info, hands, played, mover); uit.append((c, bool(o), np.round(sign * np.asarray(U), 4)))
        P.imp = 0; return uit
    def kap(B, lay, w, h, hands, played, viewer, mover, gr, left, info, t0):
        """kaart_kap van player.py, met Vkaart altijd aan; de poort beslist achteraf"""
        seats, winners, _ = R.history_seats(played, R.LHO[B.dec], B.trump); du = R.PARTNER[B.dec]; side = {B.dec, du}; sign = 1 if mover in side else -1; p = len(played); won = sum(x in side for x in winners); rem = 13 - len(winners); rel = {x: B.rel(x) for x in SEATS}; reps = [g[0] for g in gr]; m = min(P.kap, len(lay))
        now = dds.solve([FP._position(R, d, B.dec, B.strain, B.trump, played) for d in lay]); DD = np.array([[won + (r[c] if mover in side else rem - r[c]) for r in now] for c in reps], float); E = np.eye(14)[np.clip(DD, 0, 13).astype(int)]
        with torch.inference_mode(): lp = Fn.log_softmax(P.hn.pol(h)[0, [CI[c] for g in gr for c in g]].float(), 0).numpy()
        hum = [float(np.exp(y).sum()) for y in np.split(lp, np.cumsum([len(g) for g in gr])[:-1])]; P.elders = np.array(hum) / sum(hum)
        j = np.argsort(-w, kind='stable')[:m]; wj = w[j] / w[j].sum(); sub = [lay[i] for i in j]; Dj = DD[:, j]; S, C, *_, own, _ = P.features(B, sub, hands)
        got = dds.solve([FP._position(R, d, B.dec, B.strain, B.trump, played + [c]) for c in reps for d in sub]) if p >= 4 else None; XS, XC = [], []
        for i, c in enumerate(reps): h2 = played + [c]; _, w2, mv2 = R.history_seats(h2, R.LHO[B.dec], B.trump); xs, xc = R.state_inputs(S, C, own, h2, Dj[i], B.need, sum(x in side for x in w2), rel[mv2]); XS.append(xs); XC.append(xc)
        with torch.inference_mode(): res, _ = vk4.call(P.net, torch.cat(XS), torch.cat(XC), vk4.cost_rows(got, R.CI) if got else None)
        pr = Fn.softmax(res.float(), -1).numpy(); T = np.stack([api._tdists(pr[i * m:(i + 1) * m], Dj[i].astype(int)) for i in range(len(reps))]); Ej = np.eye(14)[np.clip(Dj, 0, 13).astype(int)]
        oordeel = lambda X, v: P.utility(B, X, v) + P.slag * ((X @ np.arange(14.)) @ v); xs = []
        def f():
            UD = oordeel(E, w); x = kenmerken(B, p, sign, gr, DD, w, UD, hum, P.__dict__.get('info_ess', 0.)); g = P.pt.winst(x); xs.append((x, g)); U = UD + (oordeel(T, wj) - oordeel(Ej, wj)) / (1 + P.dd); vol.append(np.round(sign * U, 4))
            if g < P.poort: return UD, {r: float(w @ DD[i]) for i, r in enumerate(reps)}, 0
            return U, {r: float(w @ DD[i] + wj @ (pr[i * m:(i + 1) * m] @ np.arange(-3, 4)) * .5) for i, r in enumerate(reps)}, 1
        vol = []; K3 = drie(B, sign, gr, h, hands, played, mover, info, f)
        vast.update(sign=sign, gr=gr, hum=hum, k=K3, vol=vol, x=xs, DD=DD.astype(np.int8), w=w.astype(np.float32), j=j, T=T.astype(np.float16)); return K3[0][0], info
    P.kaart_kap = kap; v0 = P.value; ch0 = P.choose
    def value(B, T, dd, w, g=None, D=None): vast.update(lead=(B, T, dd, w, g, D)); return v0(B, T, dd, w, g, D)
    def choose(B, sign, gr, U, h, info, lam=None):
        if 'lead' in vast and 'gr' not in vast: vast.update(gr=gr, h=h, lam=lam)
        return ch0(B, sign, gr, U, h, info, lam)
    bod, oud = lees(f'{map_}/bod.jsonl'), lees(f'{map_}/{BASIS}.jsonl'); fn = f'{map_}/uit/w{deel}.pkl'; os.makedirs(f'{map_}/uit', exist_ok=True); klaar = set()
    if os.path.exists(fn):
        with open(fn, 'rb') as f:
            while True:
                try: klaar.add(pickle.load(f)['i'])
                except EOFError: break
    for i in per_paar([i for i in range(a, b) if i % K == deel and i not in klaar and i in bod and 'RB' in oud.get(i, {})]):
        g = bod[i]; d = {SEATS[x]: [CARDS[c] for c in h] for x, h in enumerate(deal(i))}; rij = []; t1 = time.time(); fout = []
        for tafel in ('RB', 'BR'):
            B = Board(SEATS[i % 4], g['vul'], g['calls'], 'IMPs', 'ben'); du = R.PARTNER[B.dec]; x = oud[i][tafel][1]; x = [x[q:q + 2] for q in range(0, len(x), 2)]; se, win, _ = R.history_seats(x, R.LHO[B.dec], B.trump); P.pool = {}; PL.EXPECT.clear(); st = []
            for p in range(48):
                mv = se[p]
                if (mv in (B.dec, du)) != (tafel == 'RB'): continue
                z = zlib.crc32(f'{i}.{tafel}.{p}'.encode()); P.gen.manual_seed(z); P.rng = np.random.default_rng(z); vast.clear(); pl = x[:p]
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        if p: P.card(B, {y: d[y] for y in {B.dec if mv == du else mv, du}}, pl)
                        else:
                            P.value, P.choose = value, choose; hand = {mv: d[mv]}
                            try: P.lead(B, d[mv])
                            finally: P.value, P.choose = v0, ch0
                            B_, T, dd, w, dl, D = vast['lead']; gr, h, lam = vast['gr'], vast['h'], vast['lam']; P.elders = P.mensen(h, gr); q = P.elders
                            K3 = drie(B, -1, gr, h, hand, [], mv, dict(mover=mv), lambda: (P.value(B, T, dd, w, dl, D=D), {}, 1), lam); vast.clear(); vast.update(sign=-1, gr=gr, hum=q, k=K3, DD=dd.astype(np.int8), w=w.astype(np.float32), j=np.arange(len(w)), T=T.astype(np.float16))
                    if 'k' in vast: st.append(dict(i=i, t=tafel, p=p, strain=B.strain, need=B.need, pts=B.pts, toen=x[p], won=sum(y in (B.dec, du) for y in win[:p // 4]), mv=mv, **vast))
                except Exception as e: fout.append((tafel, p, repr(e), traceback.format_exc()[-600:]))
            for r, y in zip(st, dds.solve([FP._position(R, d, B.dec, B.strain, B.trump, x[:r['p']]) for r in st]) if st else []): m = r['p'] // 4; r['echt'] = {c: int(r['won'] + (v if r['sign'] > 0 else 13 - m - v)) for c, v in y.items()}
            rij += st
        if os.environ.get('LICHT'):                                    # alleen keuzes en oordelen, zonder de verdelingen zelf
            for r in rij: r['x'] = [None if y is None else (None, y[1]) for y in r.get('x', [])]; [r.pop(k, None) for k in ('DD', 'w', 'j', 'T')]
        with open(fn, 'ab') as f: pickle.dump(dict(i=i, r=rij, fout=fout, s=time.time() - t1), f)
def alles(map_):
    X, F, s = [], [], 0.
    for fn in sorted(glob.glob(f'{map_}/uit/w*.pkl')):
        with open(fn, 'rb') as f:
            while True:
                try: r = pickle.load(f)
                except EOFError: break
                X.append(r); F += r['fout']; s += r['s']
    return X, F, s
def tel(map_):
    from robot.player import imps
    X, F, s = alles(map_); n = len(X); N = sum(len(x['r']) for x in X); print(f'{n} spellen (twee tafels), {N} beslissingen, {len(F)} fouten{": " + F[0][2] if F else ""}, {s / max(n, 1):.0f} s per spel')
    for m, naam in ((1, 'imp=1, andere tafel: elke kaart'), (2, 'imp=2, andere tafel: zoals mensen')):
        print(f'\n{naam}, tegen de oude telling')
        for t, wat in ((('RB', 'BR'), 'beide'), (('RB',), 'leider'), (('BR',), 'tegenspel')):
            for eerst in (0, 1):                                       # 1: alleen het eerste verschil per tafel
                per, vs, gem, k = [], [], [], 0
                for x in X:
                    y = 0.; gezien = set()
                    for r in x['r']:
                        a, b = r['k'][0][0], r['k'][m][0]
                        if r['t'] not in t or a == b or (eerst and r['t'] in gezien): continue
                        gezien.add(r['t']); k += 1; ta, tb = r['echt'][a], r['echt'][b]; v = float(r['sign'] * imps(r['pts'][tb] - r['pts'][ta])); y += v; vs.append(v); gem.append((r['sign'] * (tb - ta), (r['sign'] * ((tb >= r['need']) * 1 - (ta >= r['need'])))))
                    per.append(y)
                per, vs = np.array(per), np.array(vs); g = np.array(gem) if gem else np.zeros((1, 2)); print(f"  {wat:10s} {'eerste' if eerst else 'alle':6s} {k:5d} anders; beter {np.sum(vs > 0)}, slechter {np.sum(vs < 0)}; contract +{np.sum(g[:, 1] > 0)} -{np.sum(g[:, 1] < 0)}; slagen {g[:, 0].sum():+.0f}; {per.mean():+.4f} IMP per spel (se {per.std(ddof=1) / n ** .5:.4f})")
if __name__ == '__main__':
    sys.path.insert(0, HIER); x = sys.argv[1:]
    if x[0] == 'tel': tel(x[1])
    else: maak(int(x[1]), int(x[2]), x[3], int(x[4]), int(x[5]))
