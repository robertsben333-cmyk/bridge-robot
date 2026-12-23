"""Beslissingenbank: posities uit gespeelde partijen (Bens biedingen, echte spellen), zonder dat Ben hoeft mee te rekenen.

  python -m bench.bank VARIANT A B MAP [K]           de keuze van een variant op elke positie waar het double dummy uitmaakt
  python -m bench.bank tel MAP VARIANT [VARIANT2]    verlies per beslissing, en het gepaarde verschil

Verlies = slagen (en IMP's) die de kaart op het echte spel double dummy kost. Dat straft een kaart niet eerlijk per keer, maar
wel gemiddeld: het echte spel is een trekking uit wat de speler niet weet. Wat het niet ziet: misleiding, seinen aan partner."""
import glob, json, os, pickle, subprocess, sys, time, zlib
import numpy as np
from bench.speel import lees, HIER
def maak(v, seed=0):
    from robot.player import Player; from bench import varianten as V; return V.speler(v)
def werk(v, a, b, map_, k, K, P=None):
    os.environ['OMP_NUM_THREADS'] = '1'; os.environ['RDD_MSOLVER_THREADS'] = '1'
    import torch; torch.set_num_threads(1)
    from robot.player import Board, SEATS, CARDS, CI, O, FP, dds, imps; from robot.table import deal
    P = P or maak(v); R = P.R; G = lees(map_, 'basis'); out = os.path.join(map_, f'bank_{v}.w{k}.pkl'); klaar = set(); f = open(out, 'ab'); cap = {}; u0 = P.utility; hf = os.path.join(map_, 'hard.json'); hard = None if os.environ.get('BANK_ALLES') or not os.path.exists(hf) else json.load(open(hf))
    if hard is not None: hard = [x for x in hard if (x[0] - a) % K == k]
    for g in glob.glob(os.path.join(map_, f'bank_{v}.w*.pkl')):
        with open(g, 'rb') as h:
            while 1:
                try: klaar.add(pickle.load(h)['i'])
                except EOFError: break
    def ut(B, T, w): cap.setdefault('T', T); cap['w'] = w; return u0(B, T, w)
    P.utility = ut
    for i in range(a + k, b, K):
        g = G.get(i)
        if i in klaar or not g or 'BB' not in g: continue
        h = deal(i); H = {SEATS[x]: [CARDS[c] for c in h[x]] for x in range(4)}; B = Board(SEATS[i % 4], g['vul'], g['calls'], 'IMPs', 'ben'); s = g['BB'][1]; pl = [s[j:j + 2] for j in range(0, 104, 2)]; du = R.PARTNER[B.dec]
        seats, win, _ = R.history_seats(pl, R.LHO[B.dec], B.trump); S = dds.solve([FP._position(R, H, B.dec, B.strain, B.trump, pl[:p]) for p in range(48)]); rows = []
        for p in range(48):
            r = S[p]
            if hard is not None and [i, p] not in hard: continue
            if max(r.values()) == min(r.values()): continue
            mv = seats[p]; decl = mv in (B.dec, du); vw = B.dec if decl else mv; won = sum(x in (B.dec, du) for x in win[:p // 4]); rem = 13 - p // 4; P.pool = {}; cap.clear(); P.gen.manual_seed(zlib.crc32(f'{i}.{p}'.encode())); P.rng = np.random.default_rng(i * 100 + p); t = time.time()
            c, info = P.lead(B, H[mv]) if p == 0 else P.card(B, {vw: H[vw], du: H[du]}, pl[:p])
            st = lambda x: won + (r[x] if decl else rem - r[x]); best = st(max(r, key=r.get)); q = B.pts[best] - B.pts[st(c)]
            rows.append(dict(p=p, rol='uitkomst' if p == 0 else 'leider' if decl else 'tegen', c=c, ben=pl[p], verlies=max(r.values()) - r[c], imp=int(abs(imps(q))), vben=max(r.values()) - r[pl[p]], iben=int(abs(imps(B.pts[best] - B.pts[st(pl[p])]))), t=time.time() - t,
                 reps=info.get('reps'), T=None if 'T' not in cap else cap['T'].astype(np.float16), w=cap.get('w'), DD=info.get('DD'), echt={x: st(x) for x in r}, kijk=info.get('kijk'), nop=info.get('nop'), hum={y: o['human'] for o in info.get('options', []) for y in o.get('cards', [o['card']])}, nt=B.strain == 'N'))
        pickle.dump(dict(i=i, rows=rows, pts=B.pts, need=B.need), f); f.flush()
def laad(map_, v):
    D = {}
    for g in glob.glob(os.path.join(map_, f'bank_{v}.w*.pkl')):
        with open(g, 'rb') as h:
            while 1:
                try: x = pickle.load(h); D[x['i']] = x
                except (EOFError, pickle.UnpicklingError): break
    return D
def tel(map_, a, b=None):
    A = laad(map_, a); C = laad(map_, b) if b else None
    for rol in ('uitkomst', 'leider', 'tegen'):
        if C is not None:                                             # alleen beslissingen die beide namen
            A = {i: dict(x, rows=[r for r in x['rows'] if r['p'] in {q['p'] for q in C[i]['rows']}]) for i, x in A.items() if i in C}; C = {i: dict(C[i], rows=[r for r in C[i]['rows'] if r['p'] in {q['p'] for q in A[i]['rows']}]) for i in A}
        X = []                                                        # per spel: som van de verliezen
        for i, x in A.items():
            if C is not None and i not in C: continue
            u = [r for r in x['rows'] if r['rol'] == rol]; o = [r for r in C[i]['rows'] if r['rol'] == rol] if C is not None else [dict(verlies=r['vben'], imp=r['iben']) for r in u]
            X.append((sum(r['verlies'] for r in u), sum(r['imp'] for r in u), sum(r['verlies'] for r in o), sum(r['imp'] for r in o), len(u), sum(r['t'] for r in u)))
        X = np.array(X, float); n = len(X); d = X[:, :2] - X[:, 2:4]; m, se = d.mean(0), d.std(0, ddof=1) / n ** .5
        print(f'{rol:9s} {n} spellen {X[:, 4].sum():.0f} besl. | {a}: {X[:, 0].mean():.3f} sl {X[:, 1].mean():.3f} imp | {b or "ben"}: {X[:, 2].mean():.3f} sl {X[:, 3].mean():.3f} imp | verschil {m[0]:+.3f} ({se[0]:.3f}) sl {m[1]:+.3f} ({se[1]:.3f}) imp | {X[:, 5].sum() / X[:, 4].sum():.2f} s')
if __name__ == '__main__':
    x = sys.argv[1:]
    if x[0] == 'tel': tel(*x[1:])
    elif x[0] == '_w': werk(x[1], int(x[2]), int(x[3]), x[4], int(x[5]), int(x[6]))
    else:
        K = int(x[4]) if len(x) > 4 else 7; m = os.path.abspath(x[3]); os.environ['OMP_NUM_THREADS'] = '1'; os.environ['RDD_MSOLVER_THREADS'] = '1'
        import gc, torch; torch.set_num_threads(1); torch.set_num_interop_threads(1); from bench import varianten; P = varianten.speler(x[0]); varianten.warm(P); gc.collect(); gc.freeze(); Q = []
        for k in range(K):                                            # splitsen na het laden: gedeeld geheugen, snel klaar
            pid = os.fork()
            if not pid:
                rc = 1
                try: from rdd import msolver; msolver._pool = None; werk(x[0], int(x[1]), int(x[2]), m, k, K, P); rc = 0
                except BaseException: import traceback; traceback.print_exc()
                finally: sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
            Q.append(pid)
        print([os.waitstatus_to_exitcode(os.waitpid(q, 0)[1]) for q in Q]); tel(m, x[0])
