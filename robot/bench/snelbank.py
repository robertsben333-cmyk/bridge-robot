"""Snelle proefbank: een keer rekenen, daarna elke variant in seconden beoordelen.

  python -m bench.snelbank maak A B MAP [K]     per spel een beslissing van de leider en een van het tegenspel, tegen de nagemaakte Ben
  python -m bench.snelbank tel MAP              tabel van varianten

Per beslissing liggen er veel verdelingen klaar met gewicht, double dummy en Vkaart voor elke kaart. Een variant kiest op de ene
helft en krijgt zijn verwachte verlies op de andere helft (en omgekeerd). Dat middelt het geluk van het ene echte spel weg.
Wel te beoordelen: wegen van de oordelen, aantal verdelingen, keuzeregels. Niet: de lezing zelf (leesmaat), seinen, uitstel."""
import glob, os, pickle, sys, time
import numpy as np
from bench.stem import util, imps
def positie(P, B, H, pl, viewer, M, K, rng):
    """rij met alles wat een variant nodig heeft, of None als de keuze er niet toe doet"""
    from robot.player import FP, dds, HN, CARDS, CI, SEATS, O
    R = P.R; du = R.PARTNER[B.dec]; hands = {viewer: H[viewer], du: H[du]}; seats, win, mv = R.history_seats(pl, R.LHO[B.dec], B.trump); left = [c for c in H[mv] if c not in pl]
    if len(pl) % 4: left = [c for c in left if c[0] == pl[len(pl) // 4 * 4][0]] or left
    gr = O.equivalent_groups(left, pl[:len(pl) // 4 * 4])
    if len(gr) < 2: return None
    h, m, cnt, kn = P.look(B, hands, pl, viewer); pc = [CI[c] for c in pl]; ps = [SEATS.index(x) for x in seats]; rz = [r for r in (0, 1, 3) if r != B.rel(viewer)]; ly = lambda o: {B.seat(r): [CARDS[c] for c in range(52) if o[c] == r] for r in range(4)}
    def trek(M):
        own, q = HN.sample(P.hn, h, m, cnt, M, P.gen)
        for c, r in kn.items(): own[:, c] = r
        own, ix, n = np.unique(own, axis=0, return_index=True, return_counts=True); lw = P.wg.bod(B, own, rz) + P.wg.kaart(B, own, pc, ps, rz) - q.numpy().astype(float)[ix] + np.log(n); w = np.exp(lw - lw.max()); return own, w / w.sum()
    own, w = trek(160); j = rng.choice(len(w), 24, p=w); D = dds.solve([FP._position(R, ly(own[k]), B.dec, B.strain, B.trump, pl) for k in j]); V = np.array([[x[g[0]] for x in D] for g in gr], float)
    if (V.max(0) - V[V.mean(1).argmax()]).mean() < .04: return None
    own, w = trek(M); ess = 1 / np.sum(w ** 2)
    if len(w) > K: u = w / (rng.random(len(w)) + 1e-12); o = np.argsort(-u); tau = u[o[K]]; j = o[:K]; w = np.maximum(w[j], tau); own = own[j]; w /= w.sum()
    P.deals = lambda *a, **k: ([ly(o) for o in own], w, h); cap = {}; ut = type(P).utility; P.utility = lambda B, T, w: (cap.setdefault('T', T), ut(P, B, T, w))[1]
    try: c, info = P.card(B, hands, pl)
    finally: del P.deals, P.utility
    s = 1 if mv in (B.dec, du) else -1; return dict(rol='leider' if s > 0 else 'tegen', p=len(pl), s=s, nt=B.strain == 'N', pts=B.pts, need=B.need, reps=info['reps'], T=cap['T'].astype(np.float16), DD=info['DD'], w=w.astype(np.float32), ess=ess, hum=[{y: o['human'] for o in info['options'] for y in o['cards']}.get(c, 1e-3) for c in info['reps']], own=own, pl=pl, viewer=viewer)
def werk(a, b, m, k, K, P, M=1024, N=256):
    from bench.speel import bieding; from bench.namaak import partij; from robot.player import Board, SEATS, CARDS; from robot.table import deal
    G = bieding(m); klaar = {x['i'] for x in laad(m)}; f = open(os.path.join(m, f'snel.w{k}.pkl'), 'ab')
    for i in range(a + k, b, K):
        g = G.get(i)
        if i in klaar or not g or 'calls' not in g or all(c in ('PASS', 'X', 'XX') for c in g['calls']): continue
        t = time.time(); rng = np.random.default_rng(i); P.gen.manual_seed(i); B = Board(SEATS[i % 4], g['vul'], g['calls'], 'IMPs', 'ben'); H = {SEATS[x]: [CARDS[c] for c in h] for x, h in enumerate(deal(i))}; pl = partij(P, B, H, rng, 46); du = P.R.PARTNER[B.dec]; se = P.R.history_seats(pl, P.R.LHO[B.dec], B.trump)[0]; rows = []
        for leider in (True, False):
            for n, p in enumerate(rng.permutation([p for p in range(1, 46) if (se[p] in (B.dec, du)) == leider])[:9]):
                r = positie(P, B, H, pl[:p], B.dec if leider else se[p], M, N, rng)
                if r: rows.append(dict(r, i=i, poging=n + 1)); break
        pickle.dump(dict(i=i, rows=rows, t=time.time() - t), f); f.flush()
def laad(m):
    X = []
    for g in glob.glob(os.path.join(m, 'snel.w*.pkl')):
        with open(g, 'rb') as f:
            while 1:
                try: X.append(pickle.load(f))
                except (EOFError, pickle.UnpicklingError): break
    return X
def regel(dd=1., slag=.5, lam=.02, n=0):
    """standaardkeuze van de robot, met eigen gewichten; n: aantal verdelingen"""
    def f(r, T, D, w, rng):
        if n and n < len(w): j = rng.choice(len(w), n, p=w / w.sum()); T, D, w = T[:, j], D[:, j], np.full(n, 1 / n)
        s = r['s']; return s * (util(T, w, r['pts']) + dd * util(np.eye(14)[D], w, r['pts'])) / (1 + dd) + slag * s * ((T @ np.arange(14.) + dd * D) @ w) / (1 + dd) + lam * np.log(np.maximum(r['hum'], 2e-3))
    return f
def beoordeel(X, F, zaad=0):
    """{naam: (rol, spel, slagen, imp)} verwacht verlies per beslissing, kruislings over twee helften"""
    U = {k: [] for k in F}
    for x in X:
        for r in x['rows']:
            T = r['T'].astype(float); T /= T.sum(-1, keepdims=True); D = np.clip(r['DD'].astype(int), 0, 13); w = r['w'].astype(float); N = len(w); h = np.random.default_rng(r['i'] * 99 + zaad).permutation(N); s = r['s']
            if N < 16: continue
            for nm, f in F.items():
                a = []
                for A, C in ((h[:N // 2], h[N // 2:]), (h[N // 2:], h[:N // 2])):
                    k = int(np.argmax(f(r, T[:, A], D[:, A], w[A] / w[A].sum(), np.random.default_rng(r['i'])))); d = s * D[:, C]; b = d.max(0); u = w[C] / w[C].sum(); a.append(((b - d[k]) @ u, np.abs(imps(r['pts'][s * b] - r['pts'][D[k, C]])) @ u))
                U[nm].append((r['rol'], r['i'], *np.mean(a, 0)))
    return U
def tabel(U, basis):
    for rol in ('leider', 'tegen'):
        b = np.array([u[2:] for u in U[basis] if u[0] == rol]); n = len(b); print(f'{rol}: {n} beslissingen; {basis} verliest {b[:, 0].mean():.4f} slag, {b[:, 1].mean():.4f} imp per beslissing')
        for k, u in U.items():
            d = np.array([x[2:] for x in u if x[0] == rol]) - b; se = d.std(0) / n ** .5; print(f'  {k:22s} {d[:, 0].mean():+.4f} ({se[0]:.4f}) slag  {d[:, 1].mean():+.4f} ({se[1]:.4f}) imp   anders {np.mean(np.abs(d[:, 0]) > 1e-9):.2f}')
if __name__ == '__main__':
    x = sys.argv[1:]
    if x[0] == 'maak':
        K = int(x[4]) if len(x) > 4 else 8; m = os.path.abspath(x[3]); os.environ['OMP_NUM_THREADS'] = '1'; os.environ['RDD_MSOLVER_THREADS'] = '1'
        import gc, torch; torch.set_num_threads(1); torch.set_num_interop_threads(1); from bench import varianten; P = varianten.speler('f2,nv=0'); varianten.warm(P); gc.collect(); gc.freeze(); Q = []
        for k in range(K):
            pid = os.fork()
            if not pid:
                rc = 1
                try: from rdd import msolver; msolver._pool = None; werk(int(x[1]), int(x[2]), m, k, K, P); rc = 0
                except BaseException: import traceback; traceback.print_exc()
                finally: sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
            Q.append(pid)
        print([os.waitstatus_to_exitcode(os.waitpid(q, 0)[1]) for q in Q])
    else:
        X = laad(x[1]); print(len(X), 'spellen,', round(np.mean([a['t'] for a in X]), 1), 's per spel'); F = {'nu': regel()}
        for n in (24, 48, 96): F[f'n {n}'] = regel(n=n)
        for d in (0, .5, 2, 4, 50): F[f'dd {d}'] = regel(dd=d)
        for s in (0, .25, 1, 2): F[f'slag {s}'] = regel(slag=s)
        for l in (0, .005, .05, .1): F[f'mens {l}'] = regel(lam=l)
        tabel(beoordeel(X, F), 'nu')
