# Deal DD when declarer plays each suit the single dummy way. Where the best single dummy line (suitlayout8 table)
# misses the suit's DD tricks on the actual layout, exchange defender cards in that suit (same lengths) until the suit
# gives what the line gets, then solve the whole deal again. Per lead: declarer's DD tricks after that lead with the
# single dummy lines, so a missed guess that costs the contract shows as down.
#   python sdline.py build CLEAN.pkl TABLE.npz CACHE.npz [processes]
import os, sys, time, itertools
import numpy as np

SUITS = 'SHDC'; RANKS = 'AKQJT98765432'; HON = 'AKQJT98'; NSMALL = 6; FULL = (1 << 7) - 1
PARTNER = {'N': 'S', 'S': 'N', 'E': 'W', 'W': 'E'}; LHO = {'N': 'E', 'E': 'S', 'S': 'W', 'W': 'N'}
RHO = {v: k for k, v in LHO.items()}; SEATS = ['S', 'W', 'N', 'E']
TAB = {}; MEMO = {}; TIMEOUT = 60

def memo(fn):
    """Results of suit_swap and suit_move per suit configuration, shared over deals; cleared when large."""
    def f(*a):
        k = (fn.__name__,) + a
        if k not in MEMO:
            if len(MEMO) > 300000: MEMO.clear()
            MEMO[k] = fn(*a)
        return MEMO[k]
    f.__name__ = fn.__name__; f.__doc__ = fn.__doc__; return f

def trim():
    """Keep the suit solver's caches bounded: unbounded they fill the memory over a million deals."""
    import suitsolver8 as ss
    if ss.dd.cache_info().currsize > 3000000:
        ss.dd.cache_clear()
        if hasattr(ss, 'policy'): ss.policy.cache_clear()

def sstr(r): return ''.join(x for x in HON if x in r) + 'x' * sum(1 for x in r if x not in HON)
def rep(r): return (sum(1 << HON.index(x) for x in r if x in HON), sum(1 for x in r if x not in HON))

def load_table(path):
    if path not in TAB:
        z = np.load(path); TAB[path] = ({k: i for i, k in enumerate(z['key'].tolist())}, z['feat'])
    return TAB[path]

@memo
def suit_swap(N, S, E, W, target):
    """Exchanges of defender cards (E <-> W, lengths kept) after which the suit's DD for the declaring side is target.
    One exchange first, then two. Returns a list of (card from E, card from W) with 'x' for a small card, or None."""
    from suitsolver8 import dd
    def cards(h): return [HON[r] for r in range(7) if h[0] >> r & 1] + (['x'] if h[1] else [])
    def move(h, out, inn):
        m, x = h
        if out == 'x': x -= 1
        else: m &= ~(1 << HON.index(out))
        if inn == 'x': x += 1
        else: m |= 1 << HON.index(inn)
        return (m, x)
    singles = [(a, b) for a in cards(E) for b in cards(W) if not (a == 'x' and b == 'x')]
    for a, b in singles:
        if dd((N, move(E, a, b), S, move(W, b, a)), (), -1) == target: return [(a, b)]
    for (a1, b1), (a2, b2) in itertools.combinations(singles, 2):
        if a1 == a2 or b1 == b2: continue
        E2 = move(move(E, a1, b1), a2, b2); W2 = move(move(W, b1, a1), b2, a2)
        if E2[1] < 0 or W2[1] < 0: continue
        if dd((N, E2, S, W2), (), -1) == target: return [(a1, b1), (a2, b2)]
    return None

@memo
def suit_move(N, S, E, W, target):
    """One card from one defender to the other (lengths change by one) after which the suit's DD is target.
    Returns ('EW' or 'WE', card) or None."""
    from suitsolver8 import dd, cnt
    def cards(h): return [HON[r] for r in range(7) if h[0] >> r & 1] + (['x'] if h[1] else [])
    def take(h, c): return (h[0], h[1] - 1) if c == 'x' else (h[0] & ~(1 << HON.index(c)), h[1])
    def give(h, c): return (h[0], h[1] + 1) if c == 'x' else (h[0] | (1 << HON.index(c)), h[1])
    for c in cards(E):
        if cnt(W) < 13 and dd((N, take(E, c), S, give(W, c)), (), -1) == target: return ('EW', c)
    for c in cards(W):
        if cnt(E) < 13 and dd((N, give(E, c), S, take(W, c)), (), -1) == target: return ('WE', c)
    return None

def solve_key(args):
    """One deal and contract: (pall, dd_real, dd_swap, ddl_real[52], ddl_swap[52], swapped suits, failed suits)."""
    pbn, dec, strain, ldd, table = args
    from endplay.types import Deal, Denom, Player
    from endplay.dds import solve_board
    ix, feat = load_table(table)
    H = dict(zip(SEATS, [h.split('.') for h in pbn[2:].split(' ')]))
    ddl = np.full(52, -1, np.int8)
    for it in ldd.split():
        c, _, v = it.partition(':')
        if len(c) == 2 and c[0] in SUITS and c[1] in RANKS and v.isdigit(): ddl[SUITS.index(c[0]) * 13 + RANKS.index(c[1])] = int(v)
    have = ddl >= 0; dd_real = int(ddl[have].min()) if have.any() else -1
    pall, new, nsw, nfail, lost = 1.0, {s: list(H[s]) for s in SEATS}, 0, 0, 0
    for si in range(4):
        a, b = sstr(H[dec][si]), sstr(H[PARTNER[dec]][si])
        hi, lo = sorted([a, b], key=lambda x: (len(x), x), reverse=True)
        es = LHO[dec] if hi == a else RHO[dec]; ws = PARTNER[es]
        j = ix.get(f'{hi}/{lo}/{sstr(H[es][si])}')
        if j is None: continue
        d, sd, h0, h1 = (float(x) for x in feat[j])
        if h0 > 0.99: continue
        pall *= h0
        target = int(d) - 1 if h1 >= 0.5 else int(d) - 2
        sw = suit_swap(rep(hi), rep(lo), rep(sstr(new[es][si])), rep(sstr(new[ws][si])), target)
        if sw is None:
            mv = suit_move(rep(hi), rep(lo), rep(sstr(new[es][si])), rep(sstr(new[ws][si])), target)
            if mv is not None and compensate(new, dec, si, es if mv[0] == 'EW' else ws, ws if mv[0] == 'EW' else es, mv[1], ix, feat):
                nsw += 1; continue
            nfail += 1; lost += int(d) - target; continue
        e, w = list(new[es][si]), list(new[ws][si])
        for ce, cw in sw:
            re_ = min((r for r in e if r not in HON), key=RANKS.index, default=None) if ce == 'x' else ce
            rw = min((r for r in w if r not in HON), key=RANKS.index, default=None) if cw == 'x' else cw
            e.remove(re_); w.remove(rw); e.append(rw); w.append(re_)
        srt = lambda h: ''.join(sorted(h, key=RANKS.index))
        new[es][si], new[ws][si] = srt(e), srt(w); nsw += 1
    ddl_sw = ddl.copy()
    if nsw and have.any():
        leader = LHO[dec]
        D = Deal('S:' + ' '.join('.'.join(new[s]) for s in SEATS)); D.first = Player.find(leader.lower()) if hasattr(Player, 'find') else {'N': Player.north, 'E': Player.east, 'S': Player.south, 'W': Player.west}[leader]
        D.trump = {'S': Denom.spades, 'H': Denom.hearts, 'D': Denom.diamonds, 'C': Denom.clubs, 'N': Denom.nt}[strain]
        vals = {}
        for c, v in solve_board(D):
            vals[c.suit.name[0].upper() + c.rank.name[-1]] = 13 - v
        newlead = {s + r for s, part in zip(SUITS, new[leader]) for r in part}
        oldlead = {s + r for s, part in zip(SUITS, H[leader]) for r in part}
        for k in np.where(have)[0]:
            c = SUITS[k // 13] + RANKS[k % 13]
            if c in vals: ddl_sw[k] = vals[c]
            else:      # this card moved to partner: take the leader's nearest card in that suit (lower on a tie)
                own = sorted((x for x in newlead if x[0] == c[0] and x in vals), key=lambda x: (abs(RANKS.index(x[1]) - RANKS.index(c[1])), -RANKS.index(x[1])))
                ddl_sw[k] = vals[own[0]] if own else ddl[k]
        # equal cards the solver did not list keep the value of a listed card of the same suit and value group
        for k in np.where(have & (ddl_sw < 0))[0]: ddl_sw[k] = ddl[k]
    if lost: ddl_sw = np.where(have, np.maximum(ddl_sw - lost, 0), -1).astype(np.int8)     # no layout found: subtract
    dd_sw = int(ddl_sw[have].min()) if have.any() else -1
    return pall, dd_real, dd_sw, ddl, ddl_sw, nsw, nfail

def compensate(new, dec, si, frm, to, c, ix, feat):
    """Move card c (rank letter or 'x') of suit si from seat frm to seat to, and a small card of another suit back,
    choosing a suit whose single-suit DD and line result for declarer stay the same. Changes new in place."""
    from suitsolver8 import dd
    def real(h, c): return min((r for r in h if r not in HON), key=RANKS.index, default=None) if c == 'x' else c
    def state(nw, sj):
        a, b = sstr(nw[dec][sj]), sstr(nw[PARTNER[dec]][sj]); hi, lo = sorted([a, b], key=lambda x: (len(x), x), reverse=True)
        es = LHO[dec] if hi == a else RHO[dec]; ws = PARTNER[es]
        j = ix.get(f'{hi}/{lo}/{sstr(nw[es][sj])}')
        d = dd((rep(hi), rep(sstr(nw[es][sj])), rep(lo), rep(sstr(nw[ws][sj]))), (), -1) if hi else 0
        return (d, None if j is None else round(float(feat[j][2]), 3), len(a + b))
    rc = real(new[frm][si], c)
    if rc is None: return False
    for sj in range(4):
        if sj == si or not new[to][sj]: continue
        for back in sorted(new[to][sj], key=RANKS.index, reverse=True):          # lowest card first
            trial = {s: list(new[s]) for s in SEATS}
            trial[frm][si] = trial[frm][si].replace(rc, '', 1); trial[to][si] += rc
            trial[to][sj] = trial[to][sj].replace(back, '', 1); trial[frm][sj] += back
            if state(trial, sj) == state(new, sj):
                srt = lambda h: ''.join(sorted(h, key=RANKS.index))
                for s_ in (frm, to):
                    for k in (si, sj): new[s_][k] = srt(trial[s_][k])
                return True
    return False

class Slow(Exception): pass

def _alarm(*_): raise Slow()

def solve_safe(task):
    """solve_key with a time limit; a deal that takes too long keeps its real DD (counted as failed, nfail = -1)."""
    import signal
    i, args = task; trim()
    signal.signal(signal.SIGALRM, _alarm); signal.alarm(TIMEOUT)
    try:
        r = solve_key(args)
    except Slow:
        pbn, dec, strain, ldd, table = args
        ddl = np.full(52, -1, np.int8)
        for it in ldd.split():
            c, _, v = it.partition(':')
            if len(c) == 2 and c[0] in SUITS and c[1] in RANKS and v.isdigit(): ddl[SUITS.index(c[0]) * 13 + RANKS.index(c[1])] = int(v)
        have = ddl >= 0; d = int(ddl[have].min()) if have.any() else -1
        r = (1.0, d, d, ddl, ddl.copy(), 0, -1)
    finally:
        signal.alarm(0)
    return i, r

def keys_of(df):
    return list(zip(df['deal_pbn'].values, df['declarer'].values, df['strain'].values, df['lead_dd'].fillna('').values))

def build(clean, table, cache, procs=4, df=None):
    import pandas as pd, multiprocessing as mp
    if df is None: df = pd.read_pickle(clean)
    ks = sorted(set(keys_of(df))); t0 = time.time(); print('sdline:', len(df), 'rows,', len(ks), 'deals and contracts', flush=True)
    out = [None] * len(ks)
    with mp.Pool(procs, maxtasksperchild=200) as pool:
        for n, (i, r) in enumerate(pool.imap_unordered(solve_safe, [(i, k + (table,)) for i, k in enumerate(ks)], chunksize=200)):
            out[i] = r
            if n % 50000 == 0: print(' ', n, 'of', len(ks), round(time.time() - t0), 's', flush=True)
    np.savez_compressed(cache, key=np.array(['|'.join(k) for k in ks]), pall=np.array([o[0] for o in out], np.float32),
                        dd=np.array([o[1] for o in out], np.int8), dd_sw=np.array([o[2] for o in out], np.int8),
                        ddl=np.stack([o[3] for o in out]), ddl_sw=np.stack([o[4] for o in out]),
                        nsw=np.array([o[5] for o in out], np.int8), nfail=np.array([o[6] for o in out], np.int8))
    nsw = np.array([o[5] for o in out]); nf = np.array([o[6] for o in out])
    print(f'sdline: {len(ks)} in {time.time() - t0:.0f} s; with a swapped suit {np.mean(nsw > 0):.3f}; no swap found {np.mean(nf > 0):.4f}; too slow {np.mean(nf < 0):.5f}', flush=True)

def sd_features(df, table, cache):
    """Per row: S block (4, 13) = (expected DD after each lead with single dummy lines - need) / 3 for the leader's
    cards; C block = ((expected deal DD - need) / 3, P(every line gets its DD tricks), critical flag). Rows not in the
    cache (probes) are solved here."""
    z = np.load(cache); pos = {k: i for i, k in enumerate(z['key'].tolist())}
    pall, dd, dsw, ddl, dlsw = z['pall'], z['dd'].astype(np.float32), z['dd_sw'].astype(np.float32), z['ddl'], z['ddl_sw']
    n = len(df); idx = np.zeros(n, np.int64); extra = {}
    for i, k in enumerate(keys_of(df)):
        j = pos.get('|'.join(k))
        if j is None:
            extra[i] = solve_key(k + (table,)); j = -1
        idx[i] = j
    P = pall[idx].copy(); D = dd[idx].copy(); DS = dsw[idx].copy(); L = ddl[idx].astype(np.float32); LS = dlsw[idx].astype(np.float32)
    for i, r in extra.items():
        P[i], D[i], DS[i], L[i], LS[i] = r[0], r[1], r[2], r[3], r[4]
    need = df['need'].values.astype(np.float32); m = 1 - P
    have = L >= 0; Lexp = L - m[:, None] * (L - LS)
    Ls = np.where(have, (Lexp - need[:, None]) / 3.0, 0).astype(np.float32).reshape(-1, 4, 13)
    dexp = D - m * (D - DS); crit = ((m >= 0.5) & (DS < need) & (D >= need)).astype(np.float32)
    Cs = np.stack([(dexp - need) / 3.0, P, crit], 1).astype(np.float32)
    print('sdline features:', n, 'rows;', len(extra), 'solved here; critical miss', round(float(crit.mean()), 4), flush=True)
    return Ls, Cs, dict(pall=P, dd=D, dd_sw=DS, ddl=L, ddl_sw=LS)

if __name__ == '__main__' and sys.argv[1] == 'build':
    build(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 4)
