# Per East/West layout: what the single dummy line of suitsolver8 takes (dd, sd_exp, hit at dd, hit at dd - 1)
import sys, time, itertools
import numpy as np
from suitsolver8 import cnt, hstr, parse_hand, play1, classes, winner, trickmask, dd, policy, Holding, X, DISC, NSMALL

def best(res):
    top = max(r[0] for r in res); tied = [r for r in res if r[0] >= top - 1e-9]
    if len(tied) == 1: return tied[0]
    uniq = []
    for r in tied:
        if not any(all(abs(a - b) < 1e-12 for a, b in zip(r[1], u[1])) for u in uniq): uniq.append(r)
    return (top, tuple(sum(r[1][i] for r in uniq) / len(uniq) for i in range(len(uniq[0][1]))))

def solve(H, k=None):
    memo = {}
    def term(t): return float(t) if k is None else (1.0 if t >= k else 0.0)
    def rec(N, S, Ep, Wp, trick, leader, tricks, belief):
        key = (N, S, Ep, Wp, trick, leader, tricks, belief)
        if key in memo: return memo[key]
        nb = len(belief); pub = N[0] | S[0] | (H.Dm & ~Ep[0] & ~Wp[0])
        if not trick:
            nN, nS = cnt(N), cnt(S); nd = H.d - cnt(Ep) - cnt(Wp)
            if k is not None and tricks >= k: v = 1.0
            elif nN + nS == 0: v = term(tricks)
            elif nd == 0: v = term(tricks + max(nN, nS))
            elif k is not None and tricks + max(nN, nS) < k: v = 0.0
            else: v = None
            if v is not None: out = (v, (v,) * nb)
            else:
                res = []
                for L, Hh in ((0, N), (2, S)):
                    if cnt(Hh) == 0: continue
                    for cl in classes(Hh, pub):
                        c = cl[0]; N2, S2 = (play1(N, c), S) if L == 0 else (N, play1(S, c))
                        res.append(rec(N2, S2, Ep, Wp, ((L, c),), L, tricks, belief))
                out = best(res)
            memo[key] = out; return out
        if len(trick) == 4:
            out = rec(N, S, Ep, Wp, (), -1, tricks + (winner(trick) % 2 == 0), belief); memo[key] = out; return out
        seat = (leader + len(trick)) % 4
        if seat % 2 == 0:
            Hh = N if seat == 0 else S; res = []
            for c in ([DISC] if cnt(Hh) == 0 else [cl[0] for cl in classes(Hh, pub | trickmask(trick))]):
                N2, S2 = (play1(N, c), S) if seat == 0 else (N, play1(S, c))
                res.append(rec(N2, S2, Ep, Wp, trick + ((seat, c),), leader, tricks, belief))
            out = best(res); memo[key] = out; return out
        groups = {}
        for pos, (li, w) in enumerate(belief):
            for c, p in policy(H.hands(li, Ep, Wp, N, S), trick, leader, seat):
                groups.setdefault(c, []).append((pos, li, w * p, p))
        v = 0.0; vec = [0.0] * nb
        for c, bl in groups.items():
            m = sum(x[2] for x in bl); b2 = tuple((li, round(wp / m, 12)) for _, li, wp, _ in bl)
            Ep2, Wp2 = Ep, Wp
            if c != DISC:
                add = (lambda P: (P[0] | (1 << c), P[1]) if c != X else (P[0], P[1] + 1))
                if seat == 1: Ep2 = add(Ep)
                else: Wp2 = add(Wp)
            cv, cvec = rec(N, S, Ep2, Wp2, trick + ((seat, c),), leader, tricks, b2)
            v += m * cv
            for (pos, _, _, p), x in zip(bl, cvec): vec[pos] += p * x
        out = (v, tuple(vec)); memo[key] = out; return out
    belief = tuple((li, round(p, 12)) for li, p in enumerate(H.prior) if p > 0)
    v, vec = rec(H.N, H.S, (0, 0), (0, 0), (), -1, 0, belief)
    full = [0.0] * len(H.layouts)
    for (li, _), x in zip(belief, vec): full[li] = x
    return v, full

def work(NS):
    Ns, Ss = NS; dd.cache_clear(); policy.cache_clear()
    H = Holding(parse_hand(Ns), parse_hand(Ss))
    ddv = [dd(H.hands(li), (), -1) for li in range(len(H.layouts))]
    sd_exp, ev = solve(H); hits = {}
    for k in range(1, max(cnt(H.N), cnt(H.S)) + 1):
        pdd = sum(p for p, v in zip(H.prior, ddv) if v >= k)
        hits[k] = [float(v >= k) for v in ddv] if pdd < 1e-12 or pdd > 1 - 1e-12 else solve(H, k)[1]
    rows = []
    for li, (e, _) in enumerate(H.layouts):
        d = ddv[li]
        rows.append((f'{Ns}/{Ss}/{hstr(e)}', d, ev[li], hits[d][li] if d >= 1 else 1.0, hits[d - 1][li] if d >= 2 else 1.0))
    return f'{Ns}/{Ss}', sd_exp, rows

def holdings():
    uniq = {}
    for owners in itertools.product((0, 1, 2), repeat=7):
        Nm = sum(1 << r for r, o in enumerate(owners) if o == 0); Sm = sum(1 << r for r, o in enumerate(owners) if o == 1)
        for nx in range(NSMALL + 1):
            for sx in range(NSMALL + 1 - nx):
                N, S = (Nm, nx), (Sm, sx)
                if 3 <= cnt(N) + cnt(S) <= 10:
                    key = tuple(sorted([hstr(N), hstr(S)], key=lambda h: (len(h), h), reverse=True)); uniq[key] = key
    return list(uniq)

if __name__ == '__main__':
    import multiprocessing as mp
    todo = holdings()[::int(sys.argv[3]) if len(sys.argv) > 3 else 1]; t0 = time.time(); keys, feat, hold, sdx = [], [], [], []
    with mp.Pool(int(sys.argv[2])) as pool:
        for i, (h, sd_exp, rows) in enumerate(pool.imap_unordered(work, todo, chunksize=20)):
            hold.append(h); sdx.append(sd_exp)
            for r in rows: keys.append(r[0]); feat.append(r[1:])
            if i % 4000 == 0: print(i, 'of', len(todo), 'holdings', round(time.time() - t0), 's', flush=True)
    np.savez_compressed(sys.argv[1], key=np.array(keys), feat=np.array(feat, dtype=np.float32), hold=np.array(hold), sd_exp=np.array(sdx))
    print(len(todo), 'holdings', len(keys), 'layouts', round(time.time() - t0), 's', flush=True)
