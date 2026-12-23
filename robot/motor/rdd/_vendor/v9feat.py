# v9 features: (3) single dummy lines after the opening lead, (4) lines that play for the contract, (5) the same suit
# table seen from the defenders. Per row (deal and contract):
#   U (4, 1)      per suit: 1 - hit of the contract line (margin <= 0: line for the DD tricks; margin >= 1: safety line)
#   D (4, 3)      per suit, defenders as the pair: dd - sd_exp, 1 - hit(dd), 1 - hit(dd - 1)
#   R (2,)        P(every contract line hits), suits with a contract line below 0.9 / 4
#   G (4, 13, 3)  per card the leader holds: P(every line hits) and P(every contract line hits) with the lines declarer
#                 picks after that lead (leader's expected length in the led suit -> vacant places, table suitprior),
#                 and the expected DD margin after that lead with those contract lines
# The leader's expected length comes from vugraph: mean length by cards North/South hold in the suit and rank led.
#   python v9feat.py build CLEAN TABLE PRIORTABLE SDTABLE SDCACHE OUT [processes]
import sys, time
import numpy as np

SUITS = 'SHDC'; RANKS = 'AKQJT98765432'; HON8 = 'AKQJT98'; SEATS = ['S', 'W', 'N', 'E']
PARTNER = {'N': 'S', 'S': 'N', 'E': 'W', 'W': 'E'}; LHO = {'N': 'E', 'E': 'S', 'S': 'W', 'W': 'N'}
RHO = {v: k for k, v in LHO.items()}; G_ = {}

def sstr(r): return ''.join(x for x in HON8 if x in r) + 'x' * sum(1 for x in r if x not in HON8)
def hands(pbn): return dict(zip(SEATS, [h.split('.') for h in pbn[2:].split(' ')]))
def rowkey(pbn, dec, strain, level, ldd): return f'{pbn}|{dec}|{strain}|{int(level)}|{ldd}'

def lead_lengths(df):
    """E[leader's length in the led suit] by cards North/South hold there (0-13) and rank of the card led."""
    s, n = np.zeros((14, 13)), np.zeros((14, 13))
    for pbn, dec, ld in zip(df['deal_pbn'].values, df['declarer'].values, df['lead'].values):
        if not (isinstance(ld, str) and len(ld) == 2 and ld[0] in SUITS and ld[1] in RANKS): continue
        H = hands(pbn); si = SUITS.index(ld[0]); ns = len(H[dec][si]) + len(H[PARTNER[dec]][si])
        s[ns, RANKS.index(ld[1])] += len(H[LHO[dec]][si]); n[ns, RANKS.index(ld[1])] += 1
    EL = np.where(n >= 30, s / np.maximum(n, 1), np.nan)
    for ns in range(14):                      # thin cells: the mean over ranks for that count, else half the suit
        row = n[ns] >= 30; EL[ns, ~row] = s[ns].sum() / n[ns].sum() if n[ns].sum() >= 30 else (13 - ns) / 2
    return EL, n

def init(table, prior, EL):
    z = np.load(table); G_['T'] = dict(zip(z['key'].tolist(), z['feat'].tolist()))
    z = np.load(prior); G_['P'] = dict(zip(z['key'].tolist(), z['feat'].tolist())); G_['EL'] = EL

def one(args):
    """Features for one row; args = (pbn, dec, need, dd, ddl[52], ddl_sw[52])."""
    pbn, dec, need, ddv, ddl, dsw = args; T, PR, EL = G_['T'], G_['P'], G_['EL']
    H = hands(pbn); lead = LHO[dec]
    U = np.zeros((4, 1), np.float32); D = np.zeros((4, 3), np.float32); G = np.zeros((4, 13, 3), np.float32)
    orient, base = [], []
    for si in range(4):
        a, b = sstr(H[dec][si]), sstr(H[PARTNER[dec]][si]); hi, lo = sorted([a, b], key=lambda x: (len(x), x), reverse=True)
        e = sstr(H[LHO[dec]][si]) if hi == a else sstr(H[RHO[dec]][si])
        f = T.get(f'{hi}/{lo}/{e}'); h0, h1 = (f[2], f[3]) if f is not None else (1.0, 1.0)
        orient.append((hi, lo, e, hi == a)); base.append((h0, h1))
        # the defenders as the pair: the table's East plays after the longer defender's hand
        x, y = sstr(H[LHO[dec]][si]), sstr(H[RHO[dec]][si]); dh, dl_ = sorted([x, y], key=lambda q: (len(q), q), reverse=True)
        own = LHO[dec] if dh == x else RHO[dec]; g = T.get(f'{dh}/{dl_}/{sstr(H[LHO[own]][si])}')
        if g is not None: D[si] = (g[0] - g[1], 1 - g[2], 1 - g[3])
    m0 = ddv - need; con = [h0 if m0 <= 0 else h1 for h0, h1 in base]
    U[:, 0] = [1 - c for c in con]; R = np.array([np.prod(con), sum(c < 0.9 for c in con) / 4], np.float32)
    memo = {}
    for si in range(4):
        ns = len(H[dec][si]) + len(H[PARTNER[dec]][si]); m = 13 - ns
        for card in H[lead][si]:
            r = RANKS.index(card); k = si * 13 + r
            if ddl[k] < 0: continue
            v = int(np.clip(np.round(m - 2 * EL[ns, r]), -4, 4)); pall = pcon = 1.0; mg = ddl[k] - need
            for s in range(4):
                h0, h1 = base[s]
                if s != si and v != 0:
                    hi, lo, e, tabE_is_leader = orient[s]; dv = v if tabE_is_leader else -v
                    if (s, dv) not in memo:
                        f = PR.get(f'{dv}/{hi}/{lo}/{e}'); memo[(s, dv)] = (f[0], f[1]) if f is not None else (h0, h1)
                    h0, h1 = memo[(s, dv)]
                pall *= h0; pcon *= h0 if mg <= 0 else h1
            gap = max(ddl[k] - dsw[k], 1)
            G[si, r] = (pall, pcon, (mg - (1 - pcon) * gap) / 3.0)
    return U, D, R, G

def compute(df, table, prior, EL, I, procs=1):
    args = list(zip(df['deal_pbn'].values, df['declarer'].values, df['need'].values.astype(int), df['dd'].values.astype(int),
                    I['ddl'].astype(int), I['ddl_sw'].astype(int)))
    if procs > 1:
        import multiprocessing as mp
        with mp.Pool(procs, initializer=init, initargs=(table, prior, EL)) as pool: out = pool.map(one, args, chunksize=2000)
    else:
        init(table, prior, EL); out = [one(x) for x in args]
    return tuple(np.stack([o[j] for o in out]) for j in range(4))

def build(clean, table, prior, sdtable, sdcache, out, procs=4):
    import pandas as pd
    from sdline import sd_features
    t0 = time.time(); df = pd.read_pickle(clean)
    EL, n = lead_lengths(df); print('lead lengths from', int(n.sum()), 'leads; E[L] with 3 N/S cards, rank 2..A:', np.round(EL[3][::-1], 2).tolist(), flush=True)
    keys = [rowkey(*k) for k in zip(df['deal_pbn'].values, df['declarer'].values, df['strain'].values, df['level'].values, df['lead_dd'].fillna('').values)]
    first = {}
    for i, k in enumerate(keys): first.setdefault(k, i)
    u = df.iloc[list(first.values())].reset_index(drop=True); print('v9:', len(df), 'rows,', len(u), 'deals and contracts', flush=True)
    _, _, I = sd_features(u, sdtable, sdcache)
    U, D, R, G = compute(u, table, prior, EL, I, procs)
    np.savez_compressed(out, key=np.array(list(first)), U=U.astype(np.float16), D=D.astype(np.float16), R=R.astype(np.float16), G=G.astype(np.float16), EL=EL)
    print(f'v9: {len(u)} in {time.time() - t0:.0f} s; P(contract lines hit) {R[:, 0].mean():.3f}; defence misses a DD trick somewhere {(D[:, :, 1].max(1) > 0.5).mean():.3f}', flush=True)

def v9_features(df, table, prior, sdtable, sdcache, cache):
    """S block (n, 4, 1 + 3 + 39) and C block (n, 2) for phase3; rows not in the cache (probes) are computed here."""
    z = np.load(cache); pos = {k: i for i, k in enumerate(z['key'].tolist())}
    zU, zD, zR, zG = z['U'], z['D'], z['R'], z['G']
    keys = [rowkey(*k) for k in zip(df['deal_pbn'].values, df['declarer'].values, df['strain'].values, df['level'].values, df['lead_dd'].fillna('').values)]
    idx = np.array([pos.get(k, -1) for k in keys]); miss = np.where(idx < 0)[0]
    U, D, R, G = (x[np.clip(idx, 0, None)].astype(np.float32) for x in (zU, zD, zR, zG))
    if len(miss):
        from sdline import sd_features
        sub = df.iloc[miss].reset_index(drop=True); _, _, I = sd_features(sub, sdtable, sdcache)
        u2, d2, r2, g2 = compute(sub, table, prior, z['EL'], I, 1); U[miss], D[miss], R[miss], G[miss] = u2, d2, r2, g2
    print('v9 features:', len(df), 'rows;', len(miss), 'computed here; P(contract lines hit)', round(float(R[:, 0].mean()), 3), flush=True)
    return np.concatenate([U, D, G.reshape(len(df), 4, 39)], 2), R

if __name__ == '__main__' and sys.argv[1] == 'build':
    build(*sys.argv[2:8], int(sys.argv[8]) if len(sys.argv) > 8 else 4)
