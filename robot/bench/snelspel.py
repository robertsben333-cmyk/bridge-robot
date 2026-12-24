"""Snelle wedstrijd tegen de nagemaakte Ben, met het geluk eruit gerekend.

  python -m bench.snelspel VARIANT A B MAP [K]          robot leider (RB) en robot tegenspel (BR) op elk spel
  python -m bench.snelspel tel MAP VARIANT [VARIANT2]

Maat per tafel: IMP's tegenover de double dummy stand van het contract. Die verandert alleen als iemand een slag weggeeft, dus de
uitslag is precies de som van de weggegeven IMP's. Drie schattingen van dezelfde winst:
  echt   de uitslag zelf
  half   wat de nagemaakte Ben weggeeft vervangen door zijn verwachting (zijn kansen en het hele spel zijn bekend): zuiver
  vol    ook wat de robot weggeeft vervangen door de verwachting over een nieuwe trekking van de verborgen handen: zuiver zolang de
         lezing klopt. 'scheef' (echt min verwacht verlies van de robot) hoort rond nul te liggen.
Alles heeft een vast zaad per spel en kaart, dus twee varianten zien hetzelfde toeval."""
import glob, json, os, sys, time
import numpy as np
IMPG = np.array([15, 45, 85, 125, 165, 215, 265, 315, 365, 425, 495, 595, 745, 895, 1095, 1295, 1495, 1745, 1995, 2245, 2495, 2995, 3495, 3995]); imps = lambda d: np.sign(d) * np.searchsorted(IMPG, np.abs(d), side='right')
def zaad(*a): return int(np.random.SeedSequence(a).generate_state(1)[0])
def tafel(P, B, H, i, robot, namaak, RP, ref):
    """robot: 0 leider, 1 tegenspel. Geeft (slagen, kaarten, verliezen); positief = goed voor de robot"""
    from robot.player import FP, dds, SEATS, CARDS, CI
    R = P.R; du = R.PARTNER[B.dec]; pl = []; P.pool = {}; r0 = dds.solve([FP._position(R, H, B.dec, B.strain, B.trump, [])])[0]; par = 13 - max(r0.values()); u = imps(B.pts - B.pts[par]).astype(float); V = u[par]; rij = []; won = 0; nw = 0; t0 = time.time(); tr = 0.
    while len(pl) < 52:
        p = len(pl); _, win, mv = R.history_seats(pl, R.LHO[B.dec], B.trump) if pl else ([], [], R.LHO[B.dec]); dek = mv in (B.dec, du); won = sum(x in (B.dec, du) for x in win); rem = 13 - p // 4; left = [c for c in H[mv] if c not in pl]
        if p % 4: left = [c for c in left if c[0] == pl[p // 4 * 4][0]] or left
        if len(left) == 1: pl.append(left[0]); continue
        r = dds.solve([FP._position(R, H, B.dec, B.strain, B.trump, pl)])[0]; S = {c: won + (r[c] if dek else rem - r[c]) for c in left}; st = (max if dek else min)(S.values()); los = {c: abs(u[st] - u[S[c]]) for c in left}; sl = {c: abs(st - S[c]) for c in left}
        if dek == (robot == 0):
            P.gen.manual_seed(zaad(i, robot, p)); P.rng = np.random.default_rng(zaad(i, robot, p, 1)); t = time.time(); v = B.dec if dek else mv
            c, info = P.card(B, {v: H[v], du: H[du]}, pl) if p else P.lead(B, H[mv]); tr += time.time() - t; ver = None; vs = None
            if len(info.get('reps', [])) > 1 and p < 48:
                w, D = ref(B, {v: H[v], du: H[du]} if p else {v: H[v]}, pl, v, zaad(i, robot, p, 2), won, dek, rem); s = 1 if dek else -1; k = list(D).index(c) if c in D else None
                if k is not None: X = np.stack(list(D.values())); b = (X.max(0) if dek else X.min(0)); ver = float(np.abs(u[b] - u[X[k]]) @ w); vs = float(np.abs(b - X[k]) @ w)
            rij.append((p, 1, los[c], ver, sl[c], vs))
        else:
            l, z = namaak.kans(RP, B, H, pl, mv); o = np.argsort([CI[c] for c in l]); x = np.random.default_rng(zaad(i, robot, p, 3)).random(); c = l[o[min(int(np.searchsorted(np.cumsum(z[o]), x)), len(l) - 1)]]
            rij.append((p, 0, los[c], float(sum(a * los[y] for y, a in zip(l, z))), sl[c], float(sum(a * sl[y] for y, a in zip(l, z)))))
        pl.append(c)
    win = R.history_seats(pl, R.LHO[B.dec], B.trump)[1]; n = sum(x in (B.dec, du) for x in win); return dict(n=n, par=int(par), u=float(u[n]), k=''.join(pl), rij=[[round(y, 4) if isinstance(y, float) else y for y in map(lambda q: float(q) if isinstance(q, (np.floating,)) else q, x)] for x in rij], t=round(time.time() - t0, 1), tr=round(tr, 1))
def maak_ref(RP, M=384, N=40):
    from robot.player import FP, dds, HN, CARDS, CI, SEATS
    def ref(B, hands, pl, v, zd, won, dek, rem):
        R = RP.R; g = RP.gen; g.manual_seed(zd); rng = np.random.default_rng(zd); h, m, cnt, kn = RP.look(B, hands, pl, v); pc = [CI[c] for c in pl]; ps = [SEATS.index(x) for x in R.history_seats(pl, R.LHO[B.dec], B.trump)[0]] if pl else []; rz = [r for r in ((0, 1, 3) if pl else (0, 1, 2, 3)) if r != B.rel(v)]; own, q = HN.sample(RP.hn, h, m, cnt, M, g)
        for c, r in kn.items(): own[:, c] = r
        own, ix, n = np.unique(own, axis=0, return_index=True, return_counts=True); lw = RP.wg.bod(B, own, rz) + (RP.wg.kaart(B, own, pc, ps, rz) if pl else 0) - q.numpy().astype(float)[ix] + np.log(n); w = np.exp(lw - lw.max()); w /= w.sum(); x = w / (rng.random(len(w)) + 1e-12); o = np.argsort(-x); j = o[:N]
        w = np.maximum(w[j], x[o[N]] if len(o) > N else 0); w /= w.sum(); L = [{B.seat(r): [CARDS[c] for c in range(52) if own[k][c] == r] for r in range(4)} for k in j]; D = dds.solve([FP._position(R, d, B.dec, B.strain, B.trump, pl) for d in L]); return w, {c: np.array([won + (d[c] if dek else rem - d[c]) for d in D]) for c in D[0]}
    return ref
def werk(v, a, b, m, k, K, P, RP):
    from bench.speel import bieding, lees; from bench import namaak; from robot.player import Board, SEATS, CARDS; from robot.table import deal
    G = bieding(m); klaar = set(lees(m, 'sn_' + v)); f = open(os.path.join(m, f'sn_{v}.w{k}.jsonl'), 'a'); ref = maak_ref(RP)
    for i in range(a + k, b, K):
        g = G.get(i)
        if i in klaar or not g or 'calls' not in g or all(c in ('PASS', 'X', 'XX') for c in g['calls']): continue
        H = {SEATS[x]: [CARDS[c] for c in h] for x, h in enumerate(deal(i))}; r = dict(i=i)
        for naam, kant in (('RB', 0), ('BR', 1)): B = Board(SEATS[i % 4], g['vul'], g['calls'], 'IMPs', 'ben'); r[naam] = tafel(P, B, H, i, kant, namaak, RP, ref)
        f.write(json.dumps(r) + '\n'); f.flush()
def maten(r):
    """(echt, half, vol, scheef) per tafel in IMP's voor de robot"""
    out = []
    for naam in ('RB', 'BR'):
        x = r[naam]; s = 1 if naam == 'RB' else -1; ben = sum(q[2] for q in x['rij'] if not q[1]); bev = sum(q[3] for q in x['rij'] if not q[1]); rob = sum(q[2] for q in x['rij'] if q[1]); rov = sum(q[3] if q[3] is not None else q[2] for q in x['rij'] if q[1]); out.append((s * x['u'], bev - rob, bev - rov, rob - rov))
    return np.array(out)
def tel(m, a, b=None):
    from bench.speel import lees
    A = lees(m, 'sn_' + a); C = lees(m, 'sn_' + b) if b else None; I = sorted(i for i in A if C is None or i in C); X = np.array([maten(A[i]) - (maten(C[i]) if C else 0) for i in I]); n = len(I); print(f'{a}' + (f' min {b}' if b else '') + f': {n} spellen, {np.mean([A[i]["RB"]["t"] + A[i]["BR"]["t"] for i in I]):.0f} s per spel (robot {np.mean([A[i]["RB"]["tr"] + A[i]["BR"]["tr"] for i in I]):.0f})')
    for naam, Y in (('samen', X.sum(1)), ('leider', X[:, 0]), ('tegen', X[:, 1])): print(f'  {naam:7s}' + '  '.join(f'{t} {Y[:, j].mean():+.3f} ({Y[:, j].std(ddof=1) / n ** .5:.3f})' for j, t in enumerate(('echt', 'half', 'vol', 'scheef'))))
if __name__ == '__main__':
    x = sys.argv[1:]
    if x[0] == 'tel': tel(*x[1:])
    else:
        K = int(x[4]) if len(x) > 4 else 8; m = os.path.abspath(x[3]); os.environ['OMP_NUM_THREADS'] = '1'; os.environ['RDD_MSOLVER_THREADS'] = '1'
        import gc, torch; torch.set_num_threads(1); torch.set_num_interop_threads(1); from bench import varianten; P = varianten.speler(x[0]); RP = varianten.speler('f'); varianten.warm(P); varianten.warm(RP); gc.collect(); gc.freeze(); Q = []
        for k in range(K):
            pid = os.fork()
            if not pid:
                rc = 1
                try: from rdd import msolver; msolver._pool = None; werk(x[0], int(x[1]), int(x[2]), m, k, K, P, RP); rc = 0
                except BaseException: import traceback; traceback.print_exc()
                finally: sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
            Q.append(pid)
        print([os.waitstatus_to_exitcode(os.waitpid(q, 0)[1]) for q in Q]); tel(m, x[0])
