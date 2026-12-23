"""Empirical bid translator: from an auction to a constraint set per hand, without system knowledge or alerts.

For every call a player makes (the first MAXN non-pass calls of his side, passes before that included) the key is the
auction so far, up to and including that call. Over the hands that made that call after that auction, the translator
keeps the 5th and 95th percentile of HCP and of each suit length. It does so in three layers:
  P  the partnership (both player names), F  the system family of the partnership, A  all of vugraph.
A family is a cluster of partnerships by a fingerprint of their openings (how often 1C/1D/1H/1S/1N/2C/2D/2H/2S, and
the HCP and length behind 1C, 1D, 1N, 2C, 2D, 1H), shrunk towards the mean for pairs with few openings.
A key counts in a layer once it has at least MINN hands there. For a hand, the translator takes the player's last key
and goes down P, F, A; with none, the player's previous key, and so on.

Fit it on other deals than the ones you apply it to (cross-fitting), or the constraint knows the hand.

    from bidinfo import tables_to_hands, Translator
    hands = tables_to_hands(df)              # df: deal_pbn, dealer, vul, auction, player_N/E/S/W
    tr = Translator().fit(hands[train])
    tr.constraint(pid, keys)                 # -> (layer, depth, lo[5], hi[5]) or None; order hcp, S, H, D, C
    tr.spec(pid, keys)                       # -> hand spec in the format of rdd/constraints.py
"""
import numpy as np
import pandas as pd

SEATS = 'NESW'; SUITS = 'SHDC'; FEATS = ['hcp', 'S', 'H', 'D', 'C']
PTS = {'A': 4, 'K': 3, 'Q': 2, 'J': 1}
OPS = ['1C', '1D', '1H', '1S', '1N', '2C', '2D', '2H', '2S']
FP_MEANS = [('1C', 'hcp'), ('1C', 'C'), ('1D', 'D'), ('1D', 'hcp'), ('1N', 'hcp'), ('2C', 'hcp'), ('2D', 'D'),
            ('2D', 'hcp'), ('1H', 'hcp')]


def parse_deal(pbn):
    st = SEATS.index(pbn[0]); out = {}
    for i, h in enumerate(pbn[2:].split(' ')):
        parts = h.split('.')
        out[SEATS[(st + i) % 4]] = (sum(PTS.get(c, 0) for p in parts for c in p), *[len(p) for p in parts])
    return out


def _norm(n):
    return n.strip().lower() if isinstance(n, str) and n.strip() else None


def auction_keys(auction, dealer, maxn=3):
    """Per seat: the keys (auction prefixes ending in that seat's call) for the first maxn non-pass calls of each side."""
    calls = auction.split(); d = SEATS.index(dealer)
    nonpass = {'NS': 0, 'EW': 0}; keys = {s: [] for s in SEATS}; prefix = []
    for i, c in enumerate(calls):
        s = SEATS[(d + i) % 4]; side = 'NS' if s in 'NS' else 'EW'
        prefix.append(c)
        if i >= 3 and i == len(calls) - 1 and calls[i - 2:i + 1] == ['P', 'P', 'P']:
            break                                    # the closing pass
        if nonpass[side] >= maxn and c != 'P':
            nonpass[side] += 1; continue
        if nonpass[side] > maxn: continue
        if c != 'P': nonpass[side] += 1
        keys[s].append(' '.join(prefix))
    return keys


def tables_to_hands(df, maxn=3):
    """One row per table and seat that made at least one call: row (df index), deal, seat, pid, keys, hcp, S, H, D, C.
    Without player_N/E/S/W columns every pid is None: then only the layer 'all of vugraph' exists."""
    rows = []
    pc = ['player_N', 'player_E', 'player_S', 'player_W']
    cols = ['deal_pbn', 'dealer', 'auction'] + [c for c in pc if c in df.columns]
    for ix, r in zip(df.index, df[cols].itertuples(index=False)):
        if not isinstance(r.auction, str) or not r.auction.strip() or not isinstance(r.dealer, str) or r.dealer not in SEATS: continue
        try:
            H = parse_deal(r.deal_pbn); K = auction_keys(r.auction, r.dealer, maxn)
        except Exception:
            continue                                 # unreadable deal or auction: no constraints for this table
        names = {s: _norm(getattr(r, 'player_' + s, None)) for s in SEATS}
        for s in SEATS:
            if not K[s]: continue
            p = PARTNER_OF[s]; pid = '|'.join(sorted([names[s], names[p]])) if names[s] and names[p] else None
            rows.append((ix, r.deal_pbn, s, pid, K[s], *H[s]))
    return pd.DataFrame(rows, columns=['row', 'deal', 'seat', 'pid', 'keys'] + FEATS)


PARTNER_OF = {'N': 'S', 'S': 'N', 'E': 'W', 'W': 'E'}


class Translator:
    def __init__(self, minn=30, k=6, min_open=40, seed=0):
        self.minn, self.k, self.min_open, self.seed = minn, k, min_open, seed

    # ---- fitting
    def fit(self, hands):
        L = hands[['pid'] + FEATS + ['keys']].explode('keys').rename(columns={'keys': 'key'})
        L = L[L['key'].notna()].copy()
        op = L['key'].str.extract(r'^(?:P )*([1-7][CDHSN]|X|XX)$')[0]
        L['open'] = op.where(op.isin(OPS))
        self.fam = self._families(L)
        L['fam'] = L['pid'].map(self.fam) if len(self.fam) else np.nan
        self.A = self._stats(L, ['key'])
        LF = L.dropna(subset=['fam']); LP = L.dropna(subset=['pid'])
        self.F = self._stats(LF, ['fam', 'key']) if len(LF) else {}
        self.P = self._stats(LP, ['pid', 'key']) if len(LP) else {}
        return self

    def _fingerprints(self, L):
        o = L[L['open'].notna() & L['pid'].notna()]
        n = o.groupby('pid').size()
        fr = pd.crosstab(o['pid'], o['open']).reindex(index=n.index, columns=OPS, fill_value=0).div(n, axis=0)
        g = o['open'].value_counts(normalize=True).reindex(OPS).fillna(0)
        w = (n / (n + 10)).values[:, None]
        FP = pd.DataFrame(fr.values * w + (1 - w) * g.values[None, :], index=n.index, columns=OPS)
        for opn, col in FP_MEANS:
            x = o[o['open'] == opn].groupby('pid')[col].agg(['sum', 'count']).reindex(n.index).fillna(0)
            gm = o.loc[o['open'] == opn, col].mean()
            FP[f'{opn}_{col}'] = (x['sum'] + 5 * gm) / (x['count'] + 5)
        return FP, n

    def _families(self, L):
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        FP, n = self._fingerprints(L)
        big = n >= self.min_open
        if big.sum() < self.k:                        # no names (or too few pairs): no family layer
            self.scaler = self.km = None; self.fp, self.fp_n = FP, n
            return pd.Series(dtype=float)
        self.scaler = StandardScaler().fit(FP[big])
        self.km = KMeans(self.k, n_init=10, random_state=self.seed).fit(self.scaler.transform(FP[big]))
        self.fp, self.fp_n = FP, n
        return pd.Series(self.km.predict(self.scaler.transform(FP)), index=FP.index)

    def _stats(self, L, by):
        cnt = L.groupby(by, sort=False).size(); ok = cnt[cnt >= self.minn]
        sub = L.set_index(by).loc[ok.index]
        g = sub.groupby(level=list(range(len(by))), sort=False)[FEATS]
        lo = np.floor(g.quantile(.05)); hi = np.ceil(g.quantile(.95))
        out = {}
        for k, a, b in zip(lo.index, lo.values, hi.values):
            out[k] = (a.astype(int), b.astype(int))
        return out

    def profiles(self):
        """Mean fingerprint per family, in the data's own units, with the number of partnerships."""
        if self.km is None: return None
        P = pd.DataFrame(self.scaler.inverse_transform(self.km.cluster_centers_), columns=self.fp.columns)
        P['pairs'] = self.fam.value_counts().reindex(range(self.k)).fillna(0).astype(int).values
        return P

    # ---- applying
    def constraint(self, pid, keys, layers='PFA'):
        fm = self.fam.get(pid, None) if pid else None
        for depth in range(len(keys) - 1, -1, -1):
            k = keys[depth]
            for lay in layers:
                if lay == 'P':
                    if not pid: continue
                    s = self.P.get((pid, k))
                elif lay == 'F':
                    if fm is None: continue
                    s = self.F.get((fm, k))
                else:
                    s = self.A.get(k)
                if s is not None:
                    return lay, depth, s[0], s[1]
        return None

    def spec(self, pid, keys, layers='PFA'):
        """The constraint as a hand spec for rdd/constraints.py (None: nothing known)."""
        c = self.constraint(pid, keys, layers)
        if c is None: return None
        _, _, lo, hi = c
        sp = {'hcp': [int(lo[0]), int(hi[0])], 'len': {s: [int(lo[i + 1]), int(hi[i + 1])] for i, s in enumerate(SUITS)}}
        return sp


def crossfit(hands, folds=5, seed=12, **kw):
    """Fold per deal; for each fold a Translator fitted on the other folds. Returns (fold per row, translators)."""
    deals = hands['deal'].unique(); rng = np.random.default_rng(seed)
    f = dict(zip(deals, rng.integers(0, folds, len(deals))))
    fold = hands['deal'].map(f).values
    trs = [Translator(seed=i, **kw).fit(hands[fold != i]) for i in range(folds)]
    return fold, trs
