"""Bidder: boxes first, BEN's net for natural auctions outside the boxes, simulation ('captain') for the rest."""
import numpy as np
from hand import F, box
from bieding import Biednet, bid_id
from pairnet import Pair
ST = 'CDHSN'; PS = 'SHDCN'; IMPS = np.array([20, 50, 90, 130, 170, 220, 270, 320, 370, 430, 500, 600, 750, 900, 1100, 1300, 1500, 1750, 2000, 2250, 2500, 3000, 3500, 4000])
def imp(d): return np.sign(d) * np.searchsorted(IMPS, np.abs(d), 'right')
def rank(c): return (int(c[0]) - 1) * 5 + ST.index(c[1])
BIDS = [f'{l}{s}' for l in range(1, 8) for s in ST]; IDS = ['', '', 'P', 'X', 'XX'] + BIDS
def score(l, s, t, v, dbl=0):
    """score for declarer; l level, s strain, t tricks, v vulnerable"""
    n = l + 6; m = 2 ** dbl
    if t < n:
        d = n - t
        if not dbl: return -d * (100 if v else 50)
        return -(dbl * (200 * d + 100 * (d - 1)) if v else dbl * [0, 100, 300, 500][d] if d < 4 else dbl * (500 + 300 * (d - 3)))
    b = {'C': 20, 'D': 20}.get(s, 30); q = (b * l + (10 if s == 'N' else 0)) * m; r = q + (50 if q < 100 else 500 if v else 300)
    if l >= 6: r += (750 if v else 500) if l == 6 else (1500 if v else 1000)
    return r + 50 * dbl + (t - n) * (b if not dbl else dbl * (200 if v else 100))
TAB = {(v, x): np.array([[score(int(c[0]), c[1], t, v, x) for t in range(14)] for c in BIDS], np.float32) for v in (0, 1) for x in (0, 1)}      # (35,14)
SI = np.array([PS.index(c[1]) for c in BIDS])
class Net(Biednet):
    def last(s, A, dealer, vul, seat, H):
        """chances for the call now due by seat, for rows with different auctions of equal length; A ids including the dealer's padding"""
        n, t = A.shape; T = [i for i in range(seat, t + 1, 4) if i >= dealer]; X = np.zeros((n, len(T), 193), np.float32); X[:, :, :2] = 1; X[:, :, 2] = vul[seat % 2]; X[:, :, 3] = vul[1 - seat % 2]
        h = H.reshape(n, 4, 13).astype(np.float32); X[:, :, 4] = (((h[:, :, :4] @ np.array([4, 3, 2, 1], np.float32)).sum(1) - 10) / 4)[:, None]; X[:, :, 5:9] = ((h.sum(2) - 3.25) / 1.75)[:, None]
        X[:, :, 9:33] = np.concatenate([h[:, :, :5], h[:, :, 5:].sum(2, keepdims=True)], 2).reshape(n, 1, 24); r = np.arange(n)
        for k, i in enumerate(T):
            for j, q in enumerate((4, 3, 2, 1)): X[r, k, 33 + 40 * j + (A[:, i - q] if i - q >= 0 else 0)] = 1
        return s.net(X)[:, -1]
class Shared: ben = None; pair = None
def shared():
    if Shared.ben is None: Shared.ben = Net(); Shared.pair = Pair()
    return Shared
OPT = dict(comp=1, extra=1, K=300, out=128, judge=1, mute=1, jmin=.05, jsure=.9, jn=96, jp=.2, jse=.5)
class Rules:             # filled in by the system file: ranges(pos, vul), Rules.rkc(suit), trump(calls)
    ranges = rkc = trump = None
class Auction:
    def __init__(s, dealer, vul, ours, nodes):
        """vul (NS, EW); ours: the side (0 NS, 1 EW) that plays the boxes, or None; nodes: the boxes"""
        s.d, s.vul, s.ours, s.N = dealer, vul, ours, nodes; s.c = []; s.log = []; s.B = shared()
    def turn(s): return (s.d + len(s.c)) % 4
    def who(s, i): return (s.d + i) % 4
    def last(s):
        for i in range(len(s.c) - 1, -1, -1):
            if s.c[i][0] in '1234567': return i, s.c[i]
        return None, None
    def over(s): return len(s.c) >= 4 and s.c[-3:] == ['P'] * 3
    def dbl(s):
        i, _ = s.last(); x = [c for c in s.c[(i or 0) + 1:] if c in ('X', 'XX')]; return 0 if i is None or not x else 2 if x[-1] == 'XX' else 1
    def legal(s):
        i, b = s.last(); r = rank(b) if b else -1; L = ['P'] + BIDS[r + 1:]
        if b:
            opp = (s.who(i) - s.turn()) % 2; d = s.dbl()
            if opp and not d: L.append('X')
            if not opp and d == 1: L.append('XX')
        return L
    def key(s, side, n=None):
        out = []; started = False; c = s.c[:n]
        for i, x in enumerate(c):
            if not started and x == 'P': continue
            started = True; mine = s.who(i) % 2 == side
            if mine: out.append(x)
            elif x != 'P': out.append(f'({x})')
        return '-'.join(out) or 'open'
    def ctx(s, side, i):
        f = next((k for k, x in enumerate(s.c[:i]) if x != 'P'), i); r = Rules.ranges(f + 1, s.vul[side]); op = s.who(f)
        r.update(pos=f + 1, vu=s.vul[side], vt=s.vul[1 - side], ph=(s.who(i) - s.d) % 4 < f and s.who(i) != op); return r
    def rows(s, side, i):
        k = s.key(side, i); x = s.ctx(side, i)
        if i > 1 and s.c[i - 2] == '4N' and s.log[i - 2]['src'] == 'A' and s.c[i - 1] == 'P': return Rules.rkc(s.log[i - 2]['T']), x
        R = (s.N.get('P:' + k, []) if x['ph'] else []) + s.N.get(k, []); return R, x
    def trump(s, side): return Rules.trump([c for i, c in enumerate(s.c) if s.who(i) % 2 == side and c != 'P'])
    # ---- reading: which hands of seat make the calls it made
    def first(s, R, f, x, legal=None):
        a = np.full(f.n, -1); todo = np.ones(f.n, bool)
        for j, (c, e, fl, _) in enumerate(R):
            if '?' in fl or (legal is not None and c not in legal): continue
            m = todo & box(f, e, x); a[m] = j; todo &= ~m
        return a
    def fits(s, seat, H):
        """indices of the hands H that fit the own calls of seat (boxes only)"""
        idx = np.arange(len(H))
        for i, l in enumerate(s.log):
            if s.who(i) != seat or l['src'] == 'O' or not len(idx): continue
            R, x = l['rows']
            if not R: continue
            f = F(H[idx]); a = s.first(R, f, x, l['legal'])
            if l['src'] == 'S': ok = np.array([a_ >= 0 and R[a_][0] == s.c[i] for a_ in range(-1, len(R))])[a + 1]
            else:
                ok = a == -1
                if l['src'] == 'A':
                    q = np.zeros(f.n, bool)
                    for c, e, fl, _ in R:
                        if '?' in fl and c == s.c[i]: q |= box(f, e, x)
                    ok &= q
            idx = idx[ok]
        return idx
    def weights(s, seat, H, own):
        """likelihood of BEN-chosen calls of seat for the hands H"""
        T = [i for i in range(len(s.c)) if s.who(i) == seat]; u = [k for k, i in enumerate(T) if s.log[i]['src'] in 'BO']
        if not u: return np.zeros(len(H))
        P, ids = s.B.ben.kansen(s.c, s.d, s.vul, seat, H); out = np.zeros(len(H))
        for k in u:
            q = P[:, k] ** 2; out += np.log(.003 + .997 * q[:, ids[k]] / q.sum(1))
        return out
    def deal(s, seat, hand, rng=None):
        K, out = OPT['K'], OPT['out']
        rest = np.flatnonzero(hand == 0); pa = (seat + 2) % 4; L, Rr = (seat + 1) % 4, (seat + 3) % 4; got = []; n = 0; need = any(l['src'] in 'SA' or l['rows'][0] for i, l in enumerate(s.log) if s.who(i) == pa and l['src'] != 'O')
        for b in range(10 if need else 1):
            N = [4000, 20000, 40000][min(b, 2)] if need else K; q = np.argpartition(rng.random((N, 39)), 12, 1)[:, :13]; H = np.zeros((N, 52), np.int8); np.put_along_axis(H, rest[q], 1, 1)
            i = s.fits(pa, H) if need else np.arange(N); got.append(H[i]); n += len(i)
            if n >= K: break
        P = np.concatenate(got)[:K]; s.found = len(P)
        if len(P) < 4:              # nothing fits: take anything
            q = np.argpartition(rng.random((K, 39)), 12, 1)[:, :13]; P = np.zeros((K, 52), np.int8); np.put_along_axis(P, rest[q], 1, 1)
        if len(P) < K: P = P[rng.integers(0, len(P), K)]
        m = [i for i in range(len(s.c)) if s.who(i) % 2 != seat % 2 and s.c[i] != 'P']
        if m: P = np.repeat(P, 7, 0); K = len(P)
        free = 1 - hand[None] - P; r = np.where(free > 0, rng.random(free.shape), 9); o = np.argsort(r, 1)[:, :26]; A = np.zeros_like(P); np.put_along_axis(A, o[:, :13], 1, 1); Bh = free - A
        w = s.weights(pa, P, 0) + s.weights(L, A, 0) + s.weights(Rr, Bh, 0); w = np.exp(w - w.max()); w /= w.sum()
        u = (rng.random() + np.arange(out)) / out; j = np.minimum(np.searchsorted(np.cumsum(w), u), K - 1)
        D = {seat: np.repeat(hand[None], out, 0), pa: P[j], L: A[j], Rr: Bh[j]}; return D
    # ---- captain
    def declarer(s, side, strain, seat):
        for i, c in enumerate(s.c):
            if s.who(i) % 2 == side and c[0] in '1234567' and c[1] == strain: return s.who(i)
        return seat
    def values(s, D, seat):
        """expected score for us on every sample: ours (n,35), their last bid undoubled and doubled (n,)"""
        side = seat % 2; T = {}; n = len(D[seat]); v = int(s.vul[side]); O = np.zeros((n, 35), np.float32)
        for d in (seat, (seat + 2) % 4): T[d] = s.B.pair(D[d], D[(d + 2) % 4])
        for k, c in enumerate(BIDS): P = T[s.declarer(side, c[1], seat)][:, SI[k]]; O[:, k] = P @ TAB[v, 0][k]; bad = P[:, :max(0, int(c[0]) + 6 - 2)] ; O[:, k] = np.where(bad.sum(1) > .5, .5 * O[:, k] + .5 * (P @ TAB[v, 1][k]), O[:, k])
        i, b = s.last(); th = None
        if b and s.who(i) % 2 != side:
            d = s.declarer(1 - side, b[1], s.who(i)); P = s.B.pair(D[d], D[(d + 2) % 4])[:, PS.index(b[1])]; w = int(s.vul[1 - side]); k = rank(b); x = s.dbl(); th = (-(P @ TAB[w, min(x, 1)][k]), -(P @ TAB[w, 1][k]))
        return O, th
    def state(s, side):
        """(partner's call is forcing, game force on)"""
        gf = any('g' in l['fl'] for i, l in enumerate(s.log) if s.who(i) % 2 == side); p = s.log[-2] if len(s.log) > 1 else None
        return bool(p and ('f' in p['fl'] or p['src'] == 'A') and s.c[-1] == 'P'), gf
    def captain(s, seat, hand, R, x, legal, rng):
        side = seat % 2; t = s.trump(side)
        if t and '4N' in legal and not any(c == '4N' for c in s.c) and '4N' not in {r[0] for r in R}: R = R + [('4N', '@any', '?f', 'RKC')]
        s.T, s.R = t, R; D = s.deal(seat, hand, rng=rng); O, th = s.values(D, seat); f1 = F(hand[None]); forced, gf = s.state(side); i, b = s.last(); mine = b and s.who(i) % 2 == side; lo = rank(b) if b else -1; n = len(O)
        opts = {}; used = {c for c, _, fl, _ in R}; GAME = np.array([int(c[0]) >= 5 or c in ('4H', '4S', '3N') or (int(c[0]) == 4 and c[1] in 'N') for c in BIDS])
        pas = O[:, lo] if mine else th[0] if th is not None else np.zeros(n)
        W0 = np.column_stack([O, pas]); base = np.argmax(W0.mean(0)); W = imp(np.round(W0 - W0[:, [base]])).astype(np.float32)
        okp = not forced and (not gf or (mine and GAME[lo]) or (b and not mine and s.c[-1] == 'P' and False)) or (b and not mine and s.c[-1] != 'P')
        if okp: opts['P'] = W[:, 35].mean()
        for k in range(lo + 1, 35):
            c = BIDS[k]
            if c in used or (gf and not GAME[k]) or c == '4N': continue
            opts[c] = W[:, k].mean() - .02 * max(0, int(c[0]) - (int(b[0]) if b else 1))
        if th is not None and 'X' in legal and int(b[0]) >= 3 and 'X' not in used: opts['X'] = imp(np.round(th[1] - W0[:, base])).mean() - .3
        if OPT['mute'] and th is not None and len(opts) > 1:      # they are bidding too: what will they do after each contract we could name?
            top = sorted(opts, key=opts.get, reverse=True)[:5]; j = np.arange(0, n, max(1, n // OPT['jn']))
            for z in ('P', 'X'):
                if z in opts and z not in top: top.append(z)
            V = s.rollout({d: D[d][j] for d in range(4)}, seat, top, True); u = imp(np.round(V - W0[j][:, [base]])).mean(0); opts = {c: float(u[i]) for i, c in enumerate(top)}
        Pf = F(D[(seat + 2) % 4])
        for c, e, fl, _ in R:
            if '?' in fl and c in legal and box(f1, e, x)[0]: opts[c] = s.ask(s.key(side) + '-' + c, W, Pf, f1, x, rank(c), gf or 'g' in fl, GAME, 2) + .01
        if not opts: return 'P', 'C', opts
        c = max(opts, key=opts.get); src = 'A' if any(c == r[0] and '?' in r[2] for r in R) else 'C'; return c, src, opts
    def ask(s, key, W, Pf, f1, x, lo, gf, GAME, depth):
        """value of asking: per answer the best contract, chosen on one half of the sample and valued on the other"""
        R = Rules.rkc(s.T) if key.endswith('-4N') and key not in s.N else s.N.get(key, []); a = s.first(R, Pf, x); tot = 0.; n = Pf.n
        for j in np.unique(a):
            g = np.flatnonzero(a == j); r = rank(R[j][0]) if j >= 0 and R[j][0][0] in '1234567' else lo; ok = np.arange(35) > r; stay = not (gf or (j >= 0 and 'f' in R[j][2])); 
            if r >= 0 and (stay or GAME[r]): ok[r] = True
            if gf: ok &= GAME
            w = W[g][:, :35][:, ok]
            if not w.size: tot += -8 * len(g); continue
            if len(g) >= 6: a1, b1 = w[::2], w[1::2]; v = b1[:, a1.mean(0).argmax()].sum() + a1[:, b1.mean(0).argmax()].sum()
            else: v = w.sum(0).max() - .7 * len(g)
            if depth > 1 and j >= 0 and len(g) >= 12:
                k2 = key + '-' + R[j][0]
                for c, e, fl, _ in s.N.get(k2, []):
                    if '?' in fl and rank(c) > r and box(f1, e, x)[0]: v = max(v, s.ask(k2 + '-' + c, W[g], Pf.pick(g), f1, x, rank(c), gf or 'g' in fl, GAME, 1) * len(g))
            tot += v
        return tot / n
    def extra(s, seat, hand, rng):
        """below game, with much more than the calls so far promise: do not pass partner's placement"""
        b = s.c[-2]
        if b in ('X', 'XX') or rank(b) >= rank('3N'): return False
        H = np.zeros((6000, 52), np.int8); q = np.argpartition(rng.random((6000, 52)), 12, 1)[:, :13]; np.put_along_axis(H, q, 1, 1); H = H[s.fits(seat, H)]
        return len(H) > 15 and F(hand[None]).u[0] >= np.quantile(F(H).u, .85) and F(hand[None]).p[0] >= 13
    # ---- judgement: bid every layout out with the net for all four players
    def rollout(s, D, seat, cands, mute=False):
        """expected score for the side of seat, (n, len(cands)). mute: our side only passes from here (the net cannot read our artificial calls)"""
        n = len(D[seat]); m = len(cands); base = [0] * s.d + [bid_id(c) for c in s.c]; H = {d: np.tile(D[d], (m, 1)) for d in range(4)}
        A = np.zeros((n * m, len(base) + 30), np.int64); A[:, :len(base)] = base; A[:, len(base)] = np.repeat([bid_id(c) for c in cands], n)
        top = np.full(n * m, -1); who = np.zeros(n * m, int); dbl = np.zeros(n * m, int); ps = np.zeros(n * m, int); first = -np.ones((n * m, 2, 5), int); live = np.ones(n * m, bool); any_ = np.zeros(n * m, bool)
        def put(r, c, w):
            b = c >= 5; q = r[b]; top[q] = c[b] - 5; who[q] = w; dbl[q] = 0; st = top[q] % 5; f = first[q, w % 2, st] < 0; first[q[f], w % 2, st[f]] = w
            dbl[r[c == 3]] = 1; dbl[r[c == 4]] = 2; ps[r] = np.where(c == 2, ps[r] + 1, 0); any_[r] |= b; live[r] = ~((ps[r] >= 3) & any_[r] | (ps[r] >= 4))
        for t in range(s.d, len(base)): put(np.arange(n * m), A[:, t], t % 4)
        t = len(base); put(np.arange(n * m), A[:, t], seat); t += 1
        while live.any() and t < A.shape[1]:
            w = t % 4; r = np.flatnonzero(live)
            if mute and w % 2 == seat % 2: A[r, t] = 2; put(r, np.full(len(r), 2), w); t += 1; continue
            P = s.B.ben.last(A[r, :t], s.d, s.vul, w, H[w][r]); k = np.arange(40)
            ok = (k[None] >= 5) & (k[None] - 5 > top[r][:, None]); ok[:, 2] = True; opp = (who[r] - w) % 2 == 1; ok[:, 3] = any_[r] & opp & (dbl[r] == 0); ok[:, 4] = any_[r] & ~opp & (dbl[r] == 1)
            c = np.where(ok, P, -1).argmax(1); A[r, t] = c; put(r, c, w); t += 1
        s.len = t; V = np.zeros(n * m, np.float32); Q = {}
        for d in range(4):
            g = np.flatnonzero((top >= 0) & (first[np.arange(n * m), who % 2, top % 5] == d))
            if not len(g): continue
            u, inv = np.unique(g % n, return_inverse=True); T = s.B.pair(D[d][u], D[(d + 2) % 4][u]); v = int(s.vul[d % 2])
            for x in (0, 1): j = np.flatnonzero((dbl[g] > 0) == x); V[g[j]] = (T[inv[j], SI[top[g[j]]]] * TAB[v, x][top[g[j]]]).sum(1) * (1 if d % 2 == seat % 2 else -1)
        return V.reshape(m, n).T
    def judge(s, seat, hand, p, rng):
        """p: call -> chance according to the net. Close decisions go to the simulation"""
        c = sorted(p, key=lambda k: -p[k])[:4]; c = [k for k in c if p[k] > OPT['jmin']]
        if len(c) < 2: return c[0] if c else max(p, key=p.get), ''
        old = OPT['out']; OPT['out'] = OPT['jn']; D = s.deal(seat, hand, rng=rng); OPT['out'] = old; V = s.rollout(D, seat, c); W = imp(np.round(V - V[:, [0]])).astype(float); u = W.mean(0); se = W.std(0) / len(W) ** .5
        u = u - OPT['jse'] * se + OPT['jp'] * np.log([p[k] / p[c[0]] for k in c]); k = int(np.argmax(u)); return c[k], 'judge ' + ' '.join(f'{a}:{b:.2f}' for a, b in zip(c, u))
    # ---- one call
    def ben(s, seat, hand, ban=()):
        P = s.B.ben.kansen(s.c + ['P'], s.d, s.vul, seat, hand[None])[0][0, -1].copy(); L = s.legal(); p = {IDS[k]: P[k] for k in range(2, 40) if IDS[k] in L and IDS[k] not in ban}; return max(p, key=p.get), p
    def decide(s, hand, rng):
        seat = s.turn(); side = seat % 2; legal = s.legal(); e = dict(rows=([], None), legal=None, fl='', note='')
        if side != s.ours: c, _ = s.ben(seat, hand); return c, dict(e, src='O')
        R, x = s.rows(side, len(s.c)); f = F(hand[None]); e.update(rows=(R, x), legal=legal); j = s.first(R, f, x, legal)[0]; f1, gf = s.state(side)
        asks = any('?' in fl and c in legal and box(f, q, x)[0] for c, q, fl, _ in R)
        if j >= 0: c, _, fl, nt = R[j]; return c, dict(e, src='S', fl=fl if not (c == '1N' and s.key(side) == 'open' and x['nt'][0] < 15) else '', note=nt)
        our = [l for i, l in enumerate(s.log) if s.who(i) % 2 == side and not (s.c[i] == 'P' and l['src'] != 'S')]; nat = all('n' in l['fl'] for l in our)
        if our and len(s.c) > 1 and s.log[-2]['src'] == 'C' and s.c[-1] == 'P' and s.c[-2] != 'P' and not (OPT['extra'] and s.extra(seat, hand, rng)): return 'P', dict(e, src='C', note='partner placed the contract')
        if nat and not asks:
            c, p = s.ben(seat, hand, {r[0] for r in R}); nt = ''
            if OPT['judge'] and p[c] < OPT['jsure']: c, nt = s.judge(seat, hand, p, rng)
            return c, dict(e, src='B', fl='n', note=nt)
        c, src, o = s.captain(seat, hand, R, x, legal, rng); t = sorted(o.items(), key=lambda z: -z[1])[:4]
        return c, dict(e, src=src, T=s.T, rows=(s.R, x), fl='f' if src == 'A' else '', note=' '.join(f'{k}:{v:.1f}' for k, v in t) + f' n={s.found}')
    def bid(s, hands, rng, cap=60):
        while not s.over() and len(s.c) < cap: c, l = s.decide(hands[s.turn()], rng); s.c.append(c); s.log.append(l)
        return s
    def contract(s):
        i, b = s.last()
        if not b: return None
        side = s.who(i) % 2; return b, s.dbl(), s.declarer(side, b[1], s.who(i))
class Oracle(Auction):
    """ceiling measurements: ours see partner's cards ('pair') or all cards ('all') and take the call with the best outcome"""
    level = 'pair'
    def decide(s, hand, rng):
        seat = s.turn()
        if seat % 2 != s.ours: c, _ = s.ben(seat, hand); return c, dict(rows=([], None), legal=None, fl='', note='', src='O')
        pa = (seat + 2) % 4; n = 1 if s.level == 'all' else 64
        if s.level == 'all': D = {d: s.true[d][None] for d in range(4)}
        else:
            L, Rr = (seat + 1) % 4, (seat + 3) % 4; free = 1 - hand - s.true[pa]; K = 400; r = np.where(free > 0, rng.random((K, 52)), 9); o = np.argsort(r, 1)[:, :26]
            A = np.zeros((K, 52), np.int8); np.put_along_axis(A, o[:, :13], 1, 1); B = free - A; w = s.weights(L, A, 0) + s.weights(Rr, B, 0); w = np.exp(w - w.max()); j = rng.choice(K, n, p=w / w.sum()); D = {seat: np.repeat(hand[None], n, 0), pa: np.repeat(s.true[pa][None], n, 0), L: A[j], Rr: B[j].astype(np.int8)}
        c = ['P'] + [k for k in s.legal() if k != 'P' and k != 'XX']; V = s.rollout(D, seat, c, True); u = V.mean(0); k = int(np.argmax(u - .5 * np.arange(len(c)) / 40)); return c[k], dict(rows=([], None), legal=None, fl='', note='', src='C')
