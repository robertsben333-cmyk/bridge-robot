"""v10 constraint features: what each side knows about the hidden hands, as HCP and length intervals per hand, in place
of the auction. In training the intervals come from the bid translator (bidinfo.py, fitted on other deals); in the app
they come from the user or from a system. The model never sees a call, so two auctions that show the same thing give
the same input, however rare one of them is.

Per row (deal and contract), hands relative to declarer: 0 declarer, 1 LHO (opening leader), 2 dummy, 3 RHO.
A box is lo (n,4,12) and hi (n,4,12) for hcp, S, H, D, C, points in S, H, D, C, controls (A 2, K 1), longest and
shortest suit (v10.3), with has (n,4): the hand has a constraint. Every field may be free (its full range): a box with
only hcp and lengths is the v10 box. In training the extra fields are made free for a share of the rows (drop_ext), so
the model also works without them.

Features, appended after the v9 block (patch_cons.py):
  (v10.3: S (n, 4, 28), C (n, 43): the v10 blocks below, plus per suit the points-in-suit box of the 4 hands /10 (8),
  declarer's view E[points LHO, RHO] /10 (2), leader's view E[points declarer, dummy, partner] /10 (3); and in C the
  controls, longest and shortest-suit boxes of the 4 hands (24).)
  S (n, 4, 15) per suit: lo/hi length of the 4 hands /13 (8); declarer's view, LHO and RHO dealt within their boxes
      around declarer's and dummy's cards: E[length LHO], E[length RHO] /13 (2) and the contract line of the suit with
      the vacant places that view implies (suitprior table: hit at DD, hit at DD-1) (2); the opening leader's view,
      declarer, dummy and partner dealt within their boxes around his own cards: E[length] of the three /13 (3).
  C (n, 19): has (4), hcp lo/hi of the 4 hands /37 (8), declarer's view E[hcp LHO], E[hcp RHO] /20 (2), leader's view
      E[hcp declarer], E[hcp dummy], E[hcp partner] /20 (3), share of dealt hands that fit the boxes, log10 / 4 (2).

    python consfeat.py build CLEAN.pkl LAYOUT.npz PRIOR.npz OUT.npz [processes] [tries]
"""
import json, math, sys, time, zlib
import numpy as np
import pandas as pd

SEATS = 'NESW'; SUITS = 'SHDC'; RANKS = 'AKQJT98765432'; HON8 = 'AKQJT98'
LHO = {'N': 'E', 'E': 'S', 'S': 'W', 'W': 'N'}; PARTNER = {'N': 'S', 'S': 'N', 'E': 'W', 'W': 'E'}
RHO = {v: k for k, v in LHO.items()}
FREE_LO = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0]); FREE_HI = np.array([37, 13, 13, 13, 13, 10, 10, 10, 10, 12, 13, 3])
NB = len(FREE_LO); EXT = slice(5, NB)                  # box fields; EXT: the fields beyond hcp and lengths
PTS52 = np.array([[4, 3, 2, 1] + [0] * 9] * 4).reshape(52)
CTL52 = np.array([[2, 1] + [0] * 11] * 4).reshape(52)
SUIT52 = np.repeat(np.arange(4), 13)
NS, NC = 28, 43
G_ = {}


def rel(dec):
    return [dec, LHO[dec], PARTNER[dec], RHO[dec]]


def hands52(pbn):
    st = SEATS.index(pbn[0]); out = {}
    for i, h in enumerate(pbn[2:].split(' ')):
        out[SEATS[(st + i) % 4]] = np.array([si * 13 + RANKS.index(c) for si, p in enumerate(h.split('.')) for c in p], int)
    return out


def sstr(cards, si):
    r = ''.join(RANKS[c % 13] for c in sorted(cards) if c // 13 == si)
    return ''.join(x for x in HON8 if x in r) + 'x' * sum(1 for x in r if x not in HON8)


def empty_boxes(n):
    return np.tile(FREE_LO, (n, 4, 1)), np.tile(FREE_HI, (n, 4, 1)), np.zeros((n, 4), bool)


# ------------------------------------------------------------------ boxes from user specs (app) and from auctions (training)
def spec_box(spec):
    """(lo[NB], hi[NB], used, ignored fields) from a hand spec in the format of rdd/constraints.py: hcp, lengths, and
    (v10.3) suit_hcp, controls, longest/shortest (also from max_suit and shapes) and a good suit in one named suit.
    Other fields (rel, alts, not, ...) are returned as ignored: the app turns those into percentile boxes by dealing."""
    lo, hi = FREE_LO.copy(), FREE_HI.copy(); used = False; ignored = []; ign2 = []
    PTS_OF = {'A': 4, 'K': 3, 'Q': 2, 'J': 1}
    if not spec: return lo, hi, False, ignored
    s = dict(spec); lens = dict(s.pop('len', None) or {})
    for su in SUITS:
        for k in (su, su.lower()):
            if k in s and s[k]: lens[su] = s.pop(k)
    if s.get('hcp'):
        a, b = s.pop('hcp'); lo[0], hi[0] = max(0, int(a)), min(37, int(b)); used |= (lo[0], hi[0]) != (0, 37)
    else:
        s.pop('hcp', None)
    for su, v in lens.items():
        i = 1 + SUITS.index(su.upper()); lo[i], hi[i] = max(0, int(v[0])), min(13, int(v[1])); used |= (lo[i], hi[i]) != (0, 13)
    def put(i, v):
        nonlocal used
        a_, b_ = max(FREE_LO[i], int(v[0])), min(FREE_HI[i], int(v[1])); lo[i], hi[i] = max(lo[i], a_), min(hi[i], b_)
        used |= (lo[i], hi[i]) != (FREE_LO[i], FREE_HI[i])
    for su, v in dict(s.pop('suit_hcp', None) or {}).items():
        if v and su.upper() in SUITS: put(5 + SUITS.index(su.upper()), v)
    if s.get('controls'): put(9, s.pop('controls'))
    else: s.pop('controls', None)
    for k_, i_ in (('longest', 10), ('shortest', 11)):
        if s.get(k_): put(i_, s.pop(k_))
        else: s.pop(k_, None)
    if s.get('max_suit'): put(10, (4, int(s.pop('max_suit'))))
    else: s.pop('max_suit', None)
    if s.get('shapes'):
        sh_ = [str(x) for x in s.pop('shapes') if len(str(x)) == 4 and str(x).isdigit()]
        if sh_:
            put(10, (min(int(x[0]) for x in sh_), max(int(x[0]) for x in sh_))); put(11, (min(int(x[3]) for x in sh_), max(int(x[3]) for x in sh_)))
    goods = s.pop('good', None); goods = [goods] if isinstance(goods, dict) else (goods or [])
    for g in goods:      # a good suit in one named suit: at least that length and the points of the weakest `top` of `of`
        if not isinstance(g, dict) or g.get('need') is False: ign2.append('good'); continue
        sus = str(g.get('suits', 'SHDC')).upper()
        if len(sus) != 1 or sus not in SUITS: ign2.append('good'); continue
        i = SUITS.index(sus); vals = sorted(PTS_OF.get(x, 0) for x in str(g.get('of', 'AKQJ')).upper())
        put(1 + i, (int(g.get('len', 0)), 13)); put(5 + i, (sum(vals[:int(g.get('top', 0))]), 10))
    ignored = [k for k, v in s.items() if v not in (None, [], {}, '', False) and k not in ('note', 'label')]
    return lo, hi, used, sorted(set(ignored + ign2))


def boxes_from_specs(df, col='cons'):
    """Boxes from df[col]: per row None or {seat: spec} (or {'seats': {seat: spec}}). Returns lo, hi, has, ignored."""
    lo, hi, has = empty_boxes(len(df)); ignored = set()
    for i, (spec, dec) in enumerate(zip(df[col].values if col in df else [None] * len(df), df['declarer'].values)):
        if not spec: continue
        seats = spec.get('seats', spec) if isinstance(spec, dict) else {}
        seats = {str(k).upper()[:1]: v for k, v in seats.items()}
        for k, s in enumerate(rel(dec)):
            a, b, u, ig = spec_box(seats.get(s)); ignored.update(ig)
            if u: lo[i, k], hi[i, k], has[i, k] = a, b, True
    return lo, hi, has, sorted(ignored)


def boxes_from_auctions(df, train, folds=5, seed=12, log=print):
    """Boxes from the bid translator. Test rows (train False): a translator fitted on all training rows. Training rows:
    cross-fitted by deal, so a box never comes from its own deal. Returns lo, hi, has, layer ('P', 'F', 'A', '')."""
    import bidinfo
    n = len(df); lo, hi, has = empty_boxes(n); layer = np.full((n, 4), '', object)
    H = bidinfo.tables_to_hands(df); pos = {ix: i for i, ix in enumerate(df.index)}
    H['i'] = H['row'].map(pos); H['tr'] = train[H['i'].values]
    deals = H.loc[H['tr'], 'deal'].unique(); rng = np.random.default_rng(seed)
    fd = dict(zip(deals, rng.integers(0, folds, len(deals))))
    H['fold'] = np.where(H['tr'], H['deal'].map(fd).fillna(-1).astype(int), -1)
    dec = df['declarer'].values
    for f in [-1] + list(range(folds)):
        t0 = time.time()
        fit = H[H['tr'] & (H['fold'] != f)] if f >= 0 else H[H['tr']]
        tr = bidinfo.Translator(seed=max(f, 0)).fit(fit)
        app = H[H['fold'] == f] if f >= 0 else H[~H['tr']]
        for r in app.itertuples(index=False):
            c = tr.constraint(r.pid, r.keys)
            if c is None: continue
            k = rel(dec[r.i]).index(r.seat)
            lo[r.i, k], hi[r.i, k], has[r.i, k], layer[r.i, k] = c[2], c[3], True, c[0]
        log(f'translator fold {f}: fitted on {len(fit)} hands, applied to {len(app)}; families {0 if tr.km is None else tr.k}, '
            f'keys A/F/P {len(tr.A)}/{len(tr.F)}/{len(tr.P)}; {time.time() - t0:.0f} s')
    return lo, hi, has, layer


def drop_ext(lo, hi, rows, rng, p=0.35):
    """Training only (rows True): make the extra fields (points per suit, controls, longest, shortest) free in a share p
    of the rows, so the model learns boxes with only hcp and lengths too (the v10 box)."""
    lo, hi = lo.copy(), hi.copy(); m = rows & (rng.random(len(lo)) < p)
    lo[np.ix_(np.where(m)[0], np.arange(4), np.arange(5, NB))] = FREE_LO[EXT]
    hi[np.ix_(np.where(m)[0], np.arange(4), np.arange(5, NB))] = FREE_HI[EXT]
    return lo, hi


def dropout(has, rows, rng, p_seat=0.15, p_row=0.10):
    """Training only (rows True): drop a hand's box with p_seat and every box of a row with p_row, so the model also
    learns partial input and none at all (then it is v9 without auction)."""
    h = has.copy(); n = len(h)
    h[rows[:, None] & (rng.random((n, 4)) < p_seat)] = False
    h[rows & (rng.random(n) < p_row)] = False
    return h


# ------------------------------------------------------------------ expectations under the boxes
def _expect(rng, unk, k, boxes, tries):
    """Deal the unknown cards unk to k hands of 13 within boxes (list of (lo, hi) or None). Returns E[length] (k, 4),
    E[hcp] (k,), E[points per suit] (k, 4), share of dealt hands that fit (1.0 without boxes, nan when none fit)."""
    m = len(unk); nsu = np.bincount(SUIT52[unk], minlength=4); hc = PTS52[unk].sum()
    psu = np.bincount(SUIT52[unk], weights=PTS52[unk], minlength=4)
    flat = (np.tile(nsu / k, (k, 1)).astype(float), np.full(k, hc / k), np.tile(psu / k, (k, 1)).astype(float))
    if all(b is None for b in boxes) or m != 13 * k:
        return (*flat, 1.0)
    perm = np.argsort(rng.random((tries, m)), axis=1); ok = np.ones(tries, bool); L, P, Q = [], [], []
    for j in range(k):
        cj = unk[perm[:, 13 * j:13 * (j + 1)]]; sj = SUIT52[cj]; pj = PTS52[cj]
        Lj = np.stack([(sj == s).sum(1) for s in range(4)], 1); Pj = pj.sum(1)
        Qj = np.stack([(pj * (sj == s)).sum(1) for s in range(4)], 1)
        if boxes[j] is not None:
            lo, hi = boxes[j]
            F = np.column_stack([Pj, Lj, np.minimum(Qj, 10), CTL52[cj].sum(1), Lj.max(1), np.minimum(Lj.min(1), 3)])
            ok &= ((F >= lo) & (F <= hi)).all(1)
        L.append(Lj); P.append(Pj); Q.append(Qj)
    na = int(ok.sum())
    if na < 20:
        return (*flat, np.nan)
    return (np.stack([l[ok].mean(0) for l in L]), np.array([p[ok].mean() for p in P]), np.stack([q[ok].mean(0) for q in Q]), na / tries)


def _delta(EE, EW, m):
    """Vacant-place shift of suitprior (table East minus West, -4..4) that gives the expected lengths EE, EW."""
    if m <= 0: return 0
    return int(np.clip(np.round(20 * (EE - EW) / m), -4, 4))


def _seed(pbn, dec, lo, hi, has):
    """Random seed from the row's content (deal, declarer, boxes): the same input gives the same features, wherever
    the row stands and whatever its auction."""
    return zlib.crc32(f'{pbn}|{dec}|{lo.tobytes().hex()}|{hi.tobytes().hex()}|{has.tobytes().hex()}'.encode())


def one(args):
    """Features for one row: args = (pbn, declarer, lo (4,5), hi (4,5), has (4,))."""
    pbn, dec, lo, hi, has = args[:5]
    T, PR, tries = G_['T'], G_['P'], G_['tries']
    has = np.asarray(has, bool)
    lo = np.where(has[:, None], lo, FREE_LO).astype(np.int64); hi = np.where(has[:, None], hi, FREE_HI).astype(np.int64)      # a dropped box is free
    rng = np.random.default_rng(_seed(pbn, dec, lo, hi, has))
    H = hands52(pbn); R = rel(dec); box = [(lo[k], hi[k]) if has[k] else None for k in range(4)]
    S = np.zeros((4, NS), np.float32); C = np.zeros(NC, np.float32)
    # declarer's view: LHO and RHO around declarer's and dummy's cards
    known = np.concatenate([H[R[0]], H[R[2]]]); unk = np.setdiff1d(np.arange(52), known)
    Ld, Pd, Qd, ad = _expect(rng, unk, 2, [box[1], box[3]], tries)
    # the opening leader's view: declarer, dummy and partner around his own cards
    unk2 = np.setdiff1d(np.arange(52), H[R[1]])
    Ll, Pl, Ql, al = _expect(rng, unk2, 3, [box[0], box[2], box[3]], tries)
    for si in range(4):
        S[si, 0:8] = np.concatenate([[lo[k, 1 + si], hi[k, 1 + si]] for k in range(4)]) / 13
        S[si, 8:10] = Ld[0, si] / 13, Ld[1, si] / 13
        a, b = sstr(H[R[0]], si), sstr(H[R[2]], si)
        hi_, lo_ = sorted([a, b], key=lambda x: (len(x), x), reverse=True)
        owner = R[0] if hi_ == a else R[2]; tE = LHO[owner]; e = sstr(H[tE], si)
        f = T.get(f'{hi_}/{lo_}/{e}'); h0, h1 = (f[2], f[3]) if f is not None else (1.0, 1.0)
        eE, eW = (Ld[0, si], Ld[1, si]) if tE == R[1] else (Ld[1, si], Ld[0, si])
        dv = _delta(eE, eW, 13 - len(a) - len(b))
        if dv != 0 and f is not None:
            g = PR.get(f'{dv}/{hi_}/{lo_}/{e}')
            if g is not None: h0, h1 = g[0], g[1]
        S[si, 10:12] = h0, h1
        S[si, 12:15] = Ll[0, si] / 13, Ll[1, si] / 13, Ll[2, si] / 13
        S[si, 15:23] = np.concatenate([[lo[k, 5 + si], hi[k, 5 + si]] for k in range(4)]) / 10       # points in the suit, per hand
        S[si, 23:25] = Qd[0, si] / 10, Qd[1, si] / 10                                               # declarer's view: E[points LHO, RHO]
        S[si, 25:28] = Ql[0, si] / 10, Ql[1, si] / 10, Ql[2, si] / 10                               # leader's view
    C[0:4] = has
    C[4:12] = np.concatenate([[lo[k, 0], hi[k, 0]] for k in range(4)]) / 37
    C[12:14] = Pd / 20; C[14:17] = Pl / 20
    C[17] = 0 if np.isnan(ad) else math.log10(max(ad, 1e-4)) / 4
    C[18] = 0 if np.isnan(al) else math.log10(max(al, 1e-4)) / 4
    C[19:27] = np.concatenate([[lo[k, 9], hi[k, 9]] for k in range(4)]) / 12                      # controls
    C[27:35] = np.concatenate([[lo[k, 10], hi[k, 10]] for k in range(4)]) / 13                    # longest suit
    C[35:43] = np.concatenate([[lo[k, 11], hi[k, 11]] for k in range(4)]) / 3                     # shortest suit
    return S, C


def init(T, P, tries=2000):
    G_['T'], G_['P'], G_['tries'] = T, P, tries


def load_tables(layout, prior):
    z = np.load(layout); T = dict(zip(z['key'].tolist(), z['feat'].tolist()))
    z = np.load(prior); P = dict(zip(z['key'].tolist(), z['feat'].tolist()))
    return T, P


def features(df, lo, hi, has, T=None, P=None, tries=2000):
    """S (n,4,15), C (n,19) for the rows of df (columns deal_pbn, declarer). T, P: the suit_layout_8 and suitprior
    tables as dict-likes with get(); without them the ones given to init() are used."""
    if T is not None: init(T, P, tries)
    args = [(p, d, lo[i], hi[i], has[i]) for i, (p, d) in enumerate(zip(df['deal_pbn'].values, df['declarer'].values))]
    out = [one(a) for a in args]
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])


def _init_pool(layout, prior, tries):
    T, P = load_tables(layout, prior); init(T, P, tries)


def build(clean, layout, prior, out, procs=4, tries=2000):
    import multiprocessing as mp
    t0 = time.time(); log = lambda *x: print(f'[{time.time() - t0:6.0f}s]', *x, flush=True)
    df = pd.read_pickle(clean)
    train = ((df['test_deal'] == 0) & (df['test_recent'] == 0)).values
    names = [c for c in ('player_N', 'player_E', 'player_S', 'player_W') if c in df.columns]
    log(len(df), 'rows,', int(train.sum()), 'training; player name columns:', names or 'NONE (only the all-vugraph layer)')
    lo, hi, has, layer = boxes_from_auctions(df, train, log=log)
    rng = np.random.default_rng(10); has_d = dropout(has, train, rng); lo, hi = drop_ext(lo, hi, train, rng)
    lay = pd.Series(layer.ravel()).value_counts().to_dict()
    log('boxes: share of hands with a box', round(float(has.mean()), 3), 'layers', lay, '; after dropout (training)', round(float(has_d[train].mean()), 3))
    args = [(p, d, lo[i], hi[i], has_d[i]) for i, (p, d) in enumerate(zip(df['deal_pbn'].values, df['declarer'].values))]
    S = np.zeros((len(df), 4, NS), np.float16); C = np.zeros((len(df), NC), np.float16)
    with mp.Pool(procs, initializer=_init_pool, initargs=(layout, prior, tries)) as pool:
        for i, (s, c) in enumerate(pool.imap(one, args, chunksize=2000)):
            S[i], C[i] = s, c
            if i % 100000 == 0: log('features', i, 'of', len(df))
    # how often each auction occurs among the training rows (for the check on rare auctions)
    auc = df['auction'].fillna('').astype(str).str.strip()
    freq = auc[train].value_counts(); af = auc.map(freq).fillna(0).astype(np.int32).values
    np.savez_compressed(out, row=df.index.values, S=S, C=C, lo=lo.astype(np.int8), hi=hi.astype(np.int8), has=has, has_d=has_d,
                        layer=layer.astype('U1'), auc_freq=af)
    rep = dict(rows=len(df), train=int(train.sum()), names=names, box_share=float(has.mean()), layers={str(k): int(v) for k, v in lay.items()},
               box_share_train_after_dropout=float(has_d[train].mean()), seconds=round(time.time() - t0))
    json.dump(rep, open(out.replace('.npz', '_report.json'), 'w'), indent=1); log(json.dumps(rep))


def cons_features(rowid, cache, df=None, layout=None, prior=None):
    """phase3: the S and C blocks of the rows rowid (clean.pkl index) from the build cache. Rows not in the cache (the
    probe deals that probe.py adds) get the features without constraints, computed here from df and the two tables."""
    z = np.load(cache); pos = pd.Series(np.arange(len(z['row'])), index=z['row'])
    idx = pos.reindex(rowid).values; miss = np.isnan(idx); ii = np.where(miss, 0, idx).astype(np.int64)
    S, C = z['S'][ii].astype(np.float32), z['C'][ii].astype(np.float32)
    if miss.any():
        T, P = load_tables(layout, prior); sub = df.iloc[np.where(miss)[0]]
        S[miss], C[miss] = features(sub, *empty_boxes(len(sub)), T, P)
        print('constraints: rows not in the cache, without constraints:', int(miss.sum()), flush=True)
    return S, C


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'build':
    build(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]) if len(sys.argv) > 6 else 4,
          int(sys.argv[7]) if len(sys.argv) > 7 else 2000)
