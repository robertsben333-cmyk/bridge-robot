# Restraints (v9r): what a normal auction shows about declarer, dummy and the opening leader's partner, derived from
# the hands instead of from the auction. Coarse on purpose: point bands, a shown suit (5+ cards, the trump suit, dummy's
# support), balanced or not, and for the leader's partner only whether he could have overcalled (8+ points, a 5-card
# suit) and in which suit. Per suit S (n, 4, 5), per deal C (n, 21).
import numpy as np

SUITS = 'SHDC'; HCP = {'A': 4, 'K': 3, 'Q': 2, 'J': 1}
LHO = {'N': 'E', 'E': 'S', 'S': 'W', 'W': 'N'}; PARTNER = {'N': 'S', 'S': 'N', 'E': 'W', 'W': 'E'}
RHO = {v: k for k, v in LHO.items()}
B_DECL = (12, 15, 18, 21); B_DUMMY = (6, 10, 13, 16); B_PART = (8, 12); B_NS = (20, 23, 26, 29, 32)


def band(x, cuts):
    return int(np.searchsorted(np.asarray(cuts), x, side='right'))


def one(pbn, dec, strain):
    H = dict(zip('SWNE', [h.split('.') for h in pbn[2:].split(' ')]))
    d, m, p = H[dec], H[PARTNER[dec]], H[RHO[dec]]
    hcp = lambda h: sum(HCP.get(c, 0) for s in h for c in s)
    L = lambda h: [len(s) for s in h]
    bal = lambda l: int(min(l) >= 2 and sorted(l)[1] >= 3)
    hd, hm, hp = hcp(d), hcp(m), hcp(p); ld, lm, lp = L(d), L(m), L(p)
    S = np.zeros((4, 5), np.float32)
    ti = SUITS.index(strain) if strain in SUITS else -1
    for si in range(4):
        tr = si == ti
        if ld[si] >= 5 or tr: S[si, 0] = min(ld[si], 7) / 7
        if lm[si] >= 5 or (tr and lm[si] >= 3): S[si, 1] = min(lm[si], 7) / 7
        S[si, 2] = float(tr)
        if tr: S[si, 4] = (ld[si] + lm[si]) / 13
    if hp >= 8:
        c = [si for si in range(4) if lp[si] >= 5]
        if c:
            si = max(c, key=lambda k: (lp[k], -k)); S[si, 3] = min(lp[si], 7) / 7
    C = np.zeros(21, np.float32)
    C[band(hd, B_DECL)] = 1; C[5 + band(hm, B_DUMMY)] = 1; C[10 + band(hp, B_PART)] = 1
    C[13] = bal(ld); C[14] = bal(lm); C[15 + band(hd + hm, B_NS)] = 1
    return S, C


def restr_features(df):
    n = len(df); S = np.zeros((n, 4, 5), np.float32); C = np.zeros((n, 21), np.float32)
    for i, (pbn, dec, st) in enumerate(zip(df['deal_pbn'].values, df['declarer'].values, df['strain'].values)):
        S[i], C[i] = one(pbn, dec, st)
    return S, C
