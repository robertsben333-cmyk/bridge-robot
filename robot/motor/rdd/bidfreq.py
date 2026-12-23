"""How often each hand type occurs after an auction, next to the 5-95% box of bidcons.py (21 Dec 2026).

A box says what a hand may be, not how often: dealt within the box of 1NT-2C-2S-3NT, responder had 4 hearts in 53% of
the deals, against 88% in vugraph. data/bidfreq_A.npz holds, per auction prefix, a weight for every hand,
    w(hand) = f[points] * f[spades, hearts] * f[diamonds] * f[clubs]
fitted so that random hands weighted by w have the margins of the vugraph hands that made that call (shrunk to the box
as if 30 hands dealt within it were added). kaggle/vkaart4/bidfreq/ has the fit and its held-out test.

A hand spec carries it as spec['freq'] = the auction prefix. Then
  play.sample    deals with these weights: a bound of the spec that equals the auction's own box no longer cuts (the
                 weights decide, also about the 10% outside it); a bound the user changed still does;
  features()     the expected lengths and points in declarer's and the leader's view (consfeat103) are weighted means.
                 The box itself and the share of deals that fit it stay as the model was trained on.
A hand type never seen keeps the weight EPS, so a rare hand can still be dealt when the known cards leave nothing else.
"""
import os, threading
from collections import OrderedDict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.environ.get('RDD_BIDFREQ') or os.path.join(HERE, 'data', 'bidfreq_A.npz')
OFF = os.environ.get('RDD_NO_FREQ') == '1'
EPS = 0.01
SUITS = 'SHDC'
_T = None; _lock = threading.Lock(); _loc = threading.local()


def table():
    global _T
    if _T is None:
        with _lock:
            if _T is None:
                if OFF or not os.path.exists(TABLE): _T = {}
                else:
                    z = np.load(TABLE); _T = dict(ix={k: i for i, k in enumerate(z['keys'].tolist())}, q=z['q'], lo=z['lo'], hi=z['hi'], n=z['n'])
    return _T


def known(key):
    return bool(key) and key in table().get('ix', {})


def row(key):
    """The factors of a prefix (262,), or None."""
    T = table(); i = T.get('ix', {}).get(key)
    if i is None: return None
    q = T['q'][i].astype(np.float32); return np.where(q == -32768, 0, np.exp(q / 20)).astype(np.float32)


def own_box(key):
    T = table(); i = T['ix'][key]; return T['lo'][i].astype(int), T['hi'][i].astype(int)


def weight(f, hcp, L):
    """w per hand from the factors f; L: lengths (n, 4)."""
    return f[hcp] * f[38 + L[:, 0] * 14 + L[:, 1]] * f[234 + L[:, 2]] * f[248 + L[:, 3]] + EPS


def loosen(spec):
    """The spec without 'freq' and without the bounds that are the auction's own (the weights take their place)."""
    key = spec.get('freq'); s = {k: v for k, v in spec.items() if k != 'freq'}
    if not known(key): return s, None
    lo, hi = own_box(key)
    if s.get('hcp') and tuple(s['hcp']) == (lo[0], hi[0]): s.pop('hcp')
    if s.get('len'):
        s['len'] = {su: v for su, v in s['len'].items() if tuple(v) != (lo[1 + SUITS.index(su)], hi[1 + SUITS.index(su)])}
        if not s['len']: s.pop('len')
    return s, row(key)


# ------------------------------------------------------------------ expectations for the model features
_CACHE = OrderedDict(); CACHE_MAX = 4000


def _expect_w(CF, rng, unk, k, boxes, facs, tries, target=150, most=5):
    """As consfeat103._expect, with weights: E[length], E[hcp], E[points per suit]; None when too few deals count."""
    ck = (unk.tobytes(), tuple(None if b is None else (tuple(b[0]), tuple(b[1])) for b in boxes), tuple(None if f is None else f[0] for f in facs))
    with _lock:
        if ck in _CACHE: _CACHE.move_to_end(ck); return _CACHE[ck]
    onehot = (CF.SUIT52[unk][:, None] == np.arange(4)).astype(np.float32); pts = CF.PTS52[unk].astype(np.float32)
    ptsu = onehot * pts[:, None]; ctl = CF.CTL52[unk].astype(np.float32); m = len(unk)
    sw = sw2 = 0.0; A = np.zeros((k, 9))
    for _ in range(most):
        r = rng.random((tries, m), dtype=np.float32); th = np.partition(r, [13 * j - 1 for j in range(1, k)], axis=1)
        g = np.zeros((tries, m), np.int8)
        for j in range(1, k): g += r > th[:, 13 * j - 1:13 * j]
        w = np.ones(tries); X = []
        for j in range(k):
            inj = (g == j).astype(np.float32); Lj = inj @ onehot; Pj = inj @ pts; Qj = inj @ ptsu; Li = Lj.astype(np.int64)
            if facs[j] is not None: w *= weight(facs[j][1], Pj.astype(np.int64), Li)
            if boxes[j] is not None:
                lo, hi = boxes[j]
                F = np.column_stack([Pj, Lj, np.minimum(Qj, 10), inj @ ctl, Lj.max(1), np.minimum(Lj.min(1), 3)])
                w = np.where(((F >= lo) & (F <= hi)).all(1), w, 0)
            X.append(np.column_stack([Lj, Pj, Qj]))
        sw += w.sum(); sw2 += (w * w).sum()
        for j in range(k): A[j] += w @ X[j]
        if sw2 > 0 and sw * sw / sw2 >= target: break
    out = None if sw2 == 0 or sw * sw / sw2 < 15 else (A[:, :4] / sw, A[:, 4] / sw, A[:, 5:] / sw)
    with _lock:
        _CACHE[ck] = out
        while len(_CACHE) > CACHE_MAX: _CACHE.popitem(last=False)
    return out


def wrap(CF):
    """Make CF._expect use the weights of the current row (_loc.keys, per relative seat) when there are any."""
    if getattr(CF, '_expect_box', None): return
    CF._expect_box = plain = CF._expect

    def _expect(rng, unk, k, boxes, tries):
        base = plain(rng, unk, k, boxes, tries); keys = getattr(_loc, 'keys', None)
        if not keys or len(unk) != 13 * k: return base
        rel = (1, 3) if k == 2 else (0, 2, 3); facs, bx = [], []
        for r, b in zip(rel, boxes):
            key = keys[r] if b is not None else None                # a dropped box (training) drops its weights too
            f = row(key) if key else None
            if f is None: facs.append(None); bx.append(b); continue
            lo, hi = np.array(b[0]).copy(), np.array(b[1]).copy(); a, z = own_box(key)
            same = (lo[:5] == a) & (hi[:5] == z); lo[:5][same] = CF.FREE_LO[:5][same]; hi[:5][same] = CF.FREE_HI[:5][same]
            facs.append((key, f)); bx.append((lo, hi) if (lo != CF.FREE_LO).any() or (hi != CF.FREE_HI).any() else None)
        if all(f is None for f in facs): return base
        e = _expect_w(CF, rng, unk, k, bx, facs, tries)
        return base if e is None else (*e, base[-1])
    CF._expect = _expect


def features(CF, df, lo, hi, has, T, P):
    """CF.features with the weights of df['cons'][seat]['freq']; without any it is CF.features."""
    cons = df['cons'].values if 'cons' in df else [None] * len(df); K = []
    for c, dec in zip(cons, df['declarer'].values):
        s = (c.get('seats', c) if isinstance(c, dict) else None) or {}
        K.append([(s.get(x) or {}).get('freq') for x in CF.rel(dec)])
    if OFF or not any(any(k) for k in K): return CF.features(df, lo, hi, has, T, P)
    wrap(CF); CF.init(T, P, 2000); out = []
    try:
        for i, (p, d) in enumerate(zip(df['deal_pbn'].values, df['declarer'].values)):
            _loc.keys = [k if known(k) else None for k in K[i]]
            out.append(CF.one((p, d, lo[i], hi[i], has[i])))
    finally:
        _loc.keys = None
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])
