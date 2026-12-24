"""The box language compiled to intervals, so that many hands can be checked against many boxes at once.
A box is a list of alternatives; an alternative is a dict feature -> (lo, hi). phi(H) gives the features of hands.
New terms next to those of hand.py:  fh15+ points with hearts as trumps (short suits count)   Ah Kh Qh cards   Rh first or second round
control   Fh first round control   a2+ aces   =G =I =S =W game values, invitation, slam interest, weak opposite what partner has shown
(with a suit: =Gh counts fit points)   =min =max =lo =mid =hi place in the range I have shown (with a suit: fit points)"""
import re, numpy as np
SU = 'shdc'
NAMES = ['p'] + [x for x in SU] + ['p' + x for x in SU] + ['k', 't', 'u', 'y0', 'y1', 'y2', 'y3', 'bal'] + [q + x for q in 'gelrqfAKQR' for x in SU] + ['a'] + [a + '-' + b for i, a in enumerate(SU) for b in SU[i + 1:]] + ['w']
IX = {n: i for i, n in enumerate(NAMES)}; NF = len(NAMES); INF = 99
# when to bid game: where its expected IMPs against stopping are above zero, measured on 400,000 pairs of hands with single dummy trick
# chances (half of the contracts that fail are doubled). By vulnerability; major by length of the fit: my fit points and partner's average points
EV = 0; EVC = 1; INV = .7; BE = (24.3, 24.0); BEM = {8: (24.8, 24.4), 9: (23.2, 22.7), 10: (22.1, 21.5)}
FREQ = [37, 81, 136, 251, 382, 518, 652, 795, 891, 941, 935, 895, 804, 693, 574, 441, 333, 236, 160, 103, 63, 37, 22, 11, 6, 3, 1]
def avg(a, b): r = range(max(0, a), max(a, min(b, 26)) + 1); w = [FREQ[min(26, i)] for i in r]; return sum(i * v for i, v in zip(r, w)) / sum(w)
def evinv(a, b, vul, fit=0):
    """how many points below game an invitation still pays: opposite the better half of partner's range game must be clearly right"""
    g = evgame(a, b, vul, fit); be = (BEM[min(10, max(8, fit))] if fit else BE)[bool(vul)]; b = min(b, 26); return sum(k + avg((a + b) // 2 + 1, b) >= be + INV for k in range(g - (3 if fit else 2), g)) if b > a else 0
def evgame(a, b, vul, fit=0): return int(np.ceil((BEM[min(10, max(8, fit))] if fit else BE)[bool(vul)] - avg(a, b) - .25))
def phi(H):
    H = np.asarray(H, np.int16); n = len(H); a = H.reshape(n, 4, 13); L = a.sum(2); P = a[:, :, 0] * 4 + a[:, :, 1] * 3 + a[:, :, 2] * 2 + a[:, :, 3]; p = P.sum(1); sh = np.sort(L, 1)[:, ::-1]; t3 = a[:, :, :3].sum(2); t5 = a[:, :, :5].sum(2)
    good = (t3 >= 2) | (t5 >= 3); stop = (a[:, :, 0] > 0) | ((a[:, :, 1] > 0) & (L >= 2)) | ((a[:, :, 2] > 0) & (L >= 3)) | ((a[:, :, 3] > 0) & (L >= 4)); ac = a[:, :, 0].sum(1)
    X = np.zeros((n, NF), np.int16); X[:, 0] = p; X[:, 1:5] = L; X[:, 5:9] = P; X[:, 9] = (a[:, :, 0] * 2 + a[:, :, 1]).sum(1); X[:, 10] = p + sh[:, 0] + sh[:, 1]; X[:, 11] = p + np.maximum(L - 4, 0).sum(1); X[:, 12:16] = sh
    X[:, 16] = (sh[:, 3] >= 2) & (sh[:, 0] <= 5) & ((L == 2).sum(1) <= 1); s3 = np.where(L == 0, 5, np.where(L == 1, 3, np.where(L == 2, 1, 0))); s2 = np.where(L < 3, 3 - L, 0); S3, S2 = s3.sum(1), s2.sum(1)
    for i in range(4):
        x = SU[i]; X[:, IX['g' + x]] = good[:, i]; X[:, IX['e' + x]] = stop[:, i]; X[:, IX['l' + x]] = (L[:, i] >= 7) & (t3[:, i] == 3); X[:, IX['r' + x]] = ac + a[:, i, 1]; X[:, IX['q' + x]] = (a[:, i, 2] > 0) | (L[:, i] >= 6)
        X[:, IX['f' + x]] = p + np.where(L[:, i] >= 4, S3 - s3[:, i], np.where(L[:, i] == 3, S2 - s2[:, i], 0)) + np.maximum(L[:, i] - 5, 0)
        X[:, IX['A' + x]] = a[:, i, 0]; X[:, IX['K' + x]] = a[:, i, 1]; X[:, IX['Q' + x]] = a[:, i, 2]; X[:, IX['R' + x]] = np.where((a[:, i, 0] > 0) | (L[:, i] == 0), 2, np.where((a[:, i, 1] > 0) | (L[:, i] == 1), 1, 0))
    X[:, IX['a']] = ac
    X[:, IX['w']] = np.round(4.41 * a[:, :, 0].sum(1) + 2.97 * a[:, :, 1].sum(1) + 1.7 * a[:, :, 2].sum(1) + .92 * a[:, :, 3].sum(1) + .42 * a[:, :, 4].sum(1) + .19 * a[:, :, 5].sum(1) - .6)      # worth for notrump
    for i in range(4):
        for j in range(i + 1, 4): X[:, IX[SU[i] + '-' + SU[j]]] = L[:, i] - L[:, j]
    return X
NUM = re.compile(r'^(p[shdc]|f[shdc]|[shdcptkuaw])(\d+)(?:(\+)|-(\d+)|(-))?$'); CMP = re.compile(r'^([shdc])(>=|>|=)([shdc])$'); BR = 'y0 y1 y2 y3'.split()
AT = {'any': [{}], 'no': [], 'bal': [{'bal': (1, 1)}], 'unb': [{'bal': (0, 0)}], 'semi': [{'y3': (2, 9), 'y0': (0, 6)}], 'x': [{'y3': (0, 1)}], 'nx': [{'y3': (2, 9)}], '4333': [{'y0': (4, 4), 'y1': (3, 3)}], '44': [{'y1': (4, 9)}], '3s': [{'y2': (4, 9)}], '55': [{'y1': (5, 9)}], '64': [{'y0': (6, 13), 'y1': (4, 4)}], '1s': [{'y1': (0, 3)}], 'v': [{'y3': (0, 0)}],
      'op': [{'p': (12, 40)}, {'p': (10, 40), 't': (20, 99)}, {'p': (11, 11), 'y0': (6, 13)}], 'sg': [{'p': (23, 40)}, {'p': (20, 40), 't': (31, 99)}, {'p': (18, 40), 'y0': (6, 13), 't': (30, 99), 'k': (7, 20)}]}
def rg(f, lo, hi): return [{f: (lo, hi)}] if lo <= hi else []
def meet(a, b):
    """intersection of two alternatives, or None"""
    r = dict(a)
    for k, (l, h) in b.items():
        if k in r: l = max(l, r[k][0]); h = min(h, r[k][1])
        if l > h: return None
        r[k] = (l, h)
    return r
def neg(alts):
    out = [{}]
    for a in alts:
        q = []
        for k, (l, h) in a.items():
            if l > -INF: q.append({k: (-INF, l - 1)})
            if h < INF: q.append({k: (h + 1, INF)})
        out = [m for o in out for z in q if (m := meet(o, z)) is not None]
    return out
def tight(alts): return [{k: ((l if l > 0 or '-' in k else -INF), h) for k, (l, h) in a.items()} for a in alts]
BORDER = 0
DST = 0           # preempts as a choice: what they do to the opponents counts, because the auction is bid out against them
def border(r, side):
    """the hands just outside a range of points: below its lower end, above its upper end"""
    out = []
    for m in r:
        for k, (l, h) in m.items():
            if l > 0: out.append({k: (l - BORDER, l - 1)})
            if h < 40: out.append({k: (h + 1, h + BORDER)})
    return out
def term(w, x):
    if w[-1] == '~': return border(term(w[:-1], x), 0)
    if w[0] == '!': return neg(term(w[1:], x))
    if w[0] == '@': return AT[w[1:]]
    m = NUM.match(w)
    if m: n, a, plus, b, minus = m.groups(); a = int(a); return rg(n, a if not minus else -INF, INF if plus else int(b) if b else a)
    m = CMP.match(w)
    if m:
        a, o, b = m.groups(); i, j = SU.index(a), SU.index(b); d = (a + '-' + b) if i < j else (b + '-' + a); z = o == '>'
        return [{d: (0, 0)}] if o == '=' else [{d: (int(z), INF)}] if i < j else [{d: (-INF, -int(z))}]
    if w[0] == 'r' and len(w) == 3: return rg('r' + w[1], int(w[2]), int(w[2]))
    if w[0] == '%':
        k = w[1:]; ok = {'nv': not x['vu'], 'vu': x['vu'], 'fav': not x['vu'] and x['vt'], 'unf': x['vu'] and not x['vt'], 'ph': x['ph'], 'mini': x['nt'][0] <= 10, 'strong': x['nt'][0] >= 15}.get(k)
        if k.startswith('pos'): ok = str(x['pos']) in k[3:]
        return [{}] if ok else []
    if w[0] == '=':
        k = w[1:]
        if k in x: return rg('p', *x[k])
        return x['st'].rel(k)
    if EV and w in (('gn', 'in', 'wn') if EVC else ('gc', 'ic', 'wc', 'gn', 'in', 'wn')):
        a, b = x['wb'] if w[1] == 'c' else x['nt']; g = evgame(a, b, x['vu']); k = 'w' if EV > 1 else 'p'; q = evinv(a, b, x['vu'])
        if w[1] == 'c': g = max(10, g)
        return rg(k, g, INF) if w[0] == 'g' else rg(k, g - q, g - 1) if w[0] == 'i' else rg(k, -INF, g - q - 1)
    if w in ('gc', 'ic', 'wc'): g = max(11, 25 - x['wb'][0]); return rg('p', g, INF) if w == 'gc' else rg('p', g - 2, g - 1) if w == 'ic' else rg('p', -INF, g - 3)
    if w in ('gn', 'in', 'wn'): g = 25 - x['nt'][0] if x['nt'][1] - x['nt'][0] < 3 else 25 - x['nt'][0]; return rg('p', g, INF) if w == 'gn' else rg('p', g - 2, g - 1) if w == 'in' else rg('p', -INF, g - 3)
    if w == 'Gc': return rg('gc', 1, 1)
    if len(w) == 2 and w[1] in SU:
        c = w[1]
        if w[0] == 'x': return rg(c, -INF, 1)
        if w[0] == 'v': return rg(c, 0, 0)
        if w[0] in 'gelqAKQ': return rg(w, 1, 1)
        if w[0] == 'R': return rg(w, 1, 2)
        if w[0] == 'F': return rg('R' + c, 2, 2)
        if w[0] == 'N': return rg('R' + c, 0, 0)          # no first or second round control
        if w[0] == 'y': return rg(c, 2, INF)              # not short
    raise ValueError(w)
def comp(e, x):
    out = []
    for alt in e.split(' / '):
        r = [{}]
        for w in alt.split():
            t = term(w, x); r = [m for a in r for b in t if (m := meet(a, b)) is not None]
            if not r: break
        out += r
    return out
class Bank:
    """all alternatives seen so far as rows of two matrices"""
    def __init__(s): s.n = 0; s.lo = np.full((4096, NF), -INF, np.int8); s.hi = np.full((4096, NF), INF, np.int8); s.id = {}
    def add(s, a):
        k = tuple(sorted(a.items())); i = s.id.get(k)
        if i is None:
            if s.n == len(s.lo): s.lo = np.concatenate([s.lo, np.full_like(s.lo, -INF)]); s.hi = np.concatenate([s.hi, np.full_like(s.hi, INF)])
            i = s.id[k] = s.n; s.n += 1
            for f, (l, h) in a.items(): s.lo[i, IX[f]] = max(l, -INF); s.hi[i, IX[f]] = min(h, INF)
        return i
