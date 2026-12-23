"""Single-suit solver: double dummy and single dummy (declarer sees only N and S) results for a suit combination.
Model: A K Q J T 9 8 are distinct; 7..2 are interchangeable small cards (x). Declarer has unlimited entries and leads
every trick from either hand. Defenders see all cards and play a DD-best card, choosing from the lowest equivalence class
of DD-best cards and uniformly within it (gives restricted choice, no falsecards). A declarer x never beats a defender x."""
import math, itertools
from functools import lru_cache
HON = 'AKQJT98'; NH = 7; X = 7; DISC = 8; NSMALL = 6; FULL = (1 << NH) - 1
def cnt(h): return bin(h[0]).count('1') + h[1]
def hbits(m): return [r for r in range(NH) if m >> r & 1]
def hstr(h): return ''.join(HON[r] for r in hbits(h[0])) + 'x' * h[1]
def parse_hand(s): return (sum(1 << HON.index(ch) for ch in s if ch in HON), s.count('x'))
def play1(h, c):
    if c == DISC: return h
    if c == X: return (h[0], h[1] - 1)
    return (h[0] & ~(1 << c), h[1])
def classes(h, allrem):
    cl, cur = [], []
    for r in hbits(h[0]):
        if cur and all(not (allrem >> q & 1) for q in range(cur[-1] + 1, r)): cur.append(r)
        else:
            if cur: cl.append(cur)
            cur = [r]
    if cur: cl.append(cur)
    if h[1] > 0: cl.append([X])
    return cl
def winner(trick):
    best = None
    for seat, c in trick:
        if c == DISC: continue
        if best is None or c < best[1] or (c == best[1] == X and seat % 2 == 1 and best[0] % 2 == 0): best = (seat, c)
    return best[0]
def allmask(h): return h[0][0] | h[1][0] | h[2][0] | h[3][0]
def trickmask(trick):
    m = 0
    for _, c in trick:
        if c < X: m |= 1 << c
    return m

@lru_cache(maxsize=None)
def dd(hands, trick, leader):
    if not trick:
        nN, nS = cnt(hands[0]), cnt(hands[2])
        if nN + nS == 0: return 0
        if cnt(hands[1]) + cnt(hands[3]) == 0: return max(nN, nS)
        best, am = -1, allmask(hands)
        for L in (0, 2):
            if cnt(hands[L]) == 0: continue
            for cl in classes(hands[L], am):
                c = cl[0]; h2 = list(hands); h2[L] = play1(h2[L], c)
                best = max(best, dd(tuple(h2), ((L, c),), L))
        return best
    if len(trick) == 4: return (1 if winner(trick) % 2 == 0 else 0) + dd(hands, (), -1)
    seat = (leader + len(trick)) % 4; h = hands[seat]
    opts = [DISC] if cnt(h) == 0 else [cl[0] for cl in classes(h, allmask(hands) | trickmask(trick))]
    vals = []
    for c in opts:
        h2 = list(hands); h2[seat] = play1(h, c); vals.append(dd(tuple(h2), trick + ((seat, c),), leader))
    return max(vals) if seat % 2 == 0 else min(vals)

@lru_cache(maxsize=None)
def policy(hands, trick, leader, seat):
    h = hands[seat]
    if cnt(h) == 0: return ((DISC, 1.0),)
    cls = classes(h, allmask(hands) | trickmask(trick)); vals = []
    for cl in cls:
        h2 = list(hands); h2[seat] = play1(h, cl[0]); vals.append(dd(tuple(h2), trick + ((seat, cl[0]),), leader))
    m = min(vals); pick = [cl for cl, v in zip(cls, vals) if v == m][-1]
    return tuple((c, 1.0 / len(pick)) for c in pick)

class Holding:
    def __init__(self, N, S):
        self.N, self.S = N, S
        self.Dm = FULL & ~(N[0] | S[0]); self.Dx = NSMALL - N[1] - S[1]
        self.d = bin(self.Dm).count('1') + self.Dx
        self.layouts, w = [], []
        sub = hbits(self.Dm)
        for k in range(len(sub) + 1):
            for comb in itertools.combinations(sub, k):
                em = sum(1 << r for r in comb)
                for ex in range(self.Dx + 1):
                    e = k + ex
                    if e > 13 or self.d - e > 13: continue
                    self.layouts.append(((em, ex), (self.Dm & ~em, self.Dx - ex)))
                    w.append(math.comb(self.Dx, ex) * math.comb(26 - self.d, 13 - e))
        tot = sum(w); self.prior = [x / tot for x in w]
    def hands(self, li, Ep=(0, 0), Wp=(0, 0), N=None, S=None):
        (em, ex), (wm, wx) = self.layouts[li]
        return (N if N is not None else self.N, (em & ~Ep[0], ex - Ep[1]), S if S is not None else self.S, (wm & ~Wp[0], wx - Wp[1]))

def solve_sd(H, k=None):
    memo = {}
    def term(t): return t if k is None else (1.0 if t >= k else 0.0)
    def rec(N, S, Ep, Wp, trick, leader, tricks, belief):
        key = (N, S, Ep, Wp, trick, leader, tricks, belief)
        if key in memo: return memo[key]
        pub = N[0] | S[0] | (H.Dm & ~Ep[0] & ~Wp[0])
        if not trick:
            nN, nS = cnt(N), cnt(S); nd = H.d - cnt(Ep) - cnt(Wp)
            if k is not None and tricks >= k: v = 1.0
            elif nN + nS == 0: v = term(tricks)
            elif nd == 0: v = term(tricks + max(nN, nS))
            elif k is not None and tricks + max(nN, nS) < k: v = 0.0
            else:
                v = -1
                for L, Hh in ((0, N), (2, S)):
                    if cnt(Hh) == 0: continue
                    for cl in classes(Hh, pub):
                        c = cl[0]; N2, S2 = (play1(N, c), S) if L == 0 else (N, play1(S, c))
                        v = max(v, rec(N2, S2, Ep, Wp, ((L, c),), L, tricks, belief))
            memo[key] = v; return v
        if len(trick) == 4:
            v = rec(N, S, Ep, Wp, (), -1, tricks + (winner(trick) % 2 == 0), belief); memo[key] = v; return v
        seat = (leader + len(trick)) % 4
        if seat % 2 == 0:
            Hh = N if seat == 0 else S
            opts = [DISC] if cnt(Hh) == 0 else [cl[0] for cl in classes(Hh, pub | trickmask(trick))]
            v = -1
            for c in opts:
                N2, S2 = (play1(N, c), S) if seat == 0 else (N, play1(S, c))
                v = max(v, rec(N2, S2, Ep, Wp, trick + ((seat, c),), leader, tricks, belief))
            memo[key] = v; return v
        groups = {}
        for li, w in belief:
            for c, p in policy(H.hands(li, Ep, Wp, N, S), trick, leader, seat):
                groups.setdefault(c, []).append((li, w * p))
        v = 0.0
        for c, bl in groups.items():
            m = sum(w for _, w in bl); nb = tuple((li, round(w / m, 12)) for li, w in bl)
            Ep2, Wp2 = Ep, Wp
            if c != DISC:
                add = (lambda P: (P[0] | (1 << c), P[1]) if c != X else (P[0], P[1] + 1))
                if seat == 1: Ep2 = add(Ep)
                else: Wp2 = add(Wp)
            v += m * rec(N, S, Ep2, Wp2, trick + ((seat, c),), leader, tricks, nb)
        memo[key] = v; return v
    belief = tuple((li, round(p, 12)) for li, p in enumerate(H.prior) if p > 0)
    return rec(H.N, H.S, (0, 0), (0, 0), (), -1, 0, belief)

def analyse(Ns, Ss):
    dd.cache_clear(); policy.cache_clear()
    H = Holding(parse_hand(Ns), parse_hand(Ss))
    ddv = [dd(H.hands(li), (), -1) for li in range(len(H.layouts))]
    out = {'N': Ns, 'S': Ss, 'n': cnt(H.N), 's': cnt(H.S), 'dd_exp': sum(p * v for p, v in zip(H.prior, ddv)), 'sd_exp': solve_sd(H)}
    for k in range(1, max(cnt(H.N), cnt(H.S)) + 1):
        pdd = sum(p for p, v in zip(H.prior, ddv) if v >= k)
        out[f'dd_p{k}'] = pdd
        out[f'sd_p{k}'] = pdd if pdd < 1e-12 or pdd > 1 - 1e-12 else solve_sd(H, k)
    return out
def work(NS): return analyse(*NS)

if __name__ == '__main__':
    # Solve every holding with 3 to 10 cards for declarer and write suit_combination_labels_8.csv
    import sys, time
    import multiprocessing as mp
    import pandas as pd
    out = sys.argv[1] if len(sys.argv) > 1 else 'suit_combination_labels_8.csv'
    uniq = {}
    for owners in itertools.product((0, 1, 2), repeat=7):
        Nm = sum(1 << r for r, o in enumerate(owners) if o == 0); Sm = sum(1 << r for r, o in enumerate(owners) if o == 1)
        for nx in range(NSMALL + 1):
            for sx in range(NSMALL + 1 - nx):
                N, S = (Nm, nx), (Sm, sx)
                if not (3 <= cnt(N) + cnt(S) <= 10): continue
                key = tuple(sorted([hstr(N), hstr(S)], key=lambda h: (len(h), h), reverse=True))
                uniq.setdefault(key, key)
    todo = list(uniq.values()); t0 = time.time()
    with mp.Pool() as pool:
        rows = pool.map(work, todo, chunksize=50)
    lab = pd.DataFrame(rows)
    lab['decl_cards'] = lab['n'] + lab['s']; lab['bias_exp'] = lab['dd_exp'] - lab['sd_exp']
    gk = [c[4:] for c in lab.columns if c.startswith('dd_p')]
    for k in gk: lab[f'gap_p{k}'] = lab[f'dd_p{k}'] - lab[f'sd_p{k}']
    lab['max_gap'] = lab[[f'gap_p{k}' for k in gk]].max(axis=1)
    lab.to_csv(out, index=False)
    print(f'{len(lab)} holdings solved in {time.time() - t0:.0f} s -> {out}', flush=True)
