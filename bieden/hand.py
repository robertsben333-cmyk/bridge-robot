"""Hands as arrays and the box language. A hand is 52 zeros/ones, card order S,H,D,C, A..2.
Box: terms separated by spaces all hold; ' / ' separates alternatives.
  h5+ h5 h3- h4-5    length      p12-14 p15+     high card points      t24+   points + two longest suits
  h>s d>=c           compare     ch ph5+ (hcp in hearts: ph)           k3-4   controls (A=2 K=1)   Gc good clubs   rh2 two keycards for hearts, qh trump queen
  xh short, vh void, gh good suit (2 of top 3 or 3 of top 5), sh? stopper = eh   @bal @semi @unb @x @44 @64 @55 @solid
  !term  not         %nv %vu %fav %unf %pos1..4 %ph   situation       =wb =sb =nt =n2  opener's balanced ranges
  gc ic gn in wn     game force / invite opposite our 1C, our 1NT; weak opposite 1NT"""
import re, numpy as np
SU = 'shdc'; HP = np.zeros(13, np.int16); HP[:4] = 4, 3, 2, 1
class F:
    """features of n hands"""
    def __init__(s, H):
        s.H = H = np.asarray(H, np.int16); n = len(H); a = H.reshape(n, 4, 13); s.a = a; s.n = n
        s.L = a.sum(2); s.P = (a * HP).sum(2); s.p = s.P.sum(1); s.len = {x: s.L[:, i] for i, x in enumerate(SU)}; s.sp = {x: s.P[:, i] for i, x in enumerate(SU)}
        s.sh = np.sort(s.L, 1)[:, ::-1]; s.k = (a[:, :, 0] * 2 + a[:, :, 1]).sum(1); s.memo = {}
        t3 = a[:, :, :3].sum(2); t5 = a[:, :, :5].sum(2); s.good = (t3 >= 2) | (t5 >= 3); s.t = s.p + s.sh[:, 0] + s.sh[:, 1]; s.top3 = t3
        L = s.L; s.stop = (a[:, :, 0] > 0) | ((a[:, :, 1] > 0) & (L >= 2)) | ((a[:, :, 2] > 0) & (L >= 3)) | ((a[:, :, 3] > 0) & (L >= 4))
        s.u = s.p + np.maximum(L - 4, 0).sum(1)          # points plus one for every card beyond four
        s.bal = (s.sh[:, 3] >= 2) & (s.sh[:, 0] <= 5) & ((L == 2).sum(1) <= 1)
    def pick(s, idx): return F(s.H[idx])
T = re.compile(r'^(p[shdc]|[shdcptku])(\d+)(?:(\+)|-(\d+)|(-))?$'); CMP = re.compile(r'^([shdc])(>=|>|=)([shdc])$')
def term(f, w, x):
    if w[0] == '!': return ~term(f, w[1:], x)
    if w in f.memo and w[0] not in '%=gi': return f.memo[w]
    r = _term(f, w, x); f.memo[w] = r; return r
def rng(v, ab): return (v >= ab[0]) & (v <= ab[1])
def _term(f, w, x):
    m = T.match(w)
    if m:
        n, a, plus, b, minus = m.groups(); a = int(a); v = f.sp[n[1]] if len(n) == 2 else f.len[n] if n in SU else getattr(f, n)
        return v >= a if plus else (v >= a) & (v <= int(b)) if b else v <= a if minus else v == a
    m = CMP.match(w)
    if m: a, o, b = m.groups(); a, b = f.len[a], f.len[b]; return a >= b if o == '>=' else a > b if o == '>' else a == b
    if w[0] == 'r' and len(w) == 3:
        i = SU.index(w[1]); q = f.a[:, :, 0].sum(1) + f.a[:, i, 1]; return (q == int(w[2])) if w[2] != '3' else q == 3
    if w[0] == 'q' and len(w) == 2: i = SU.index(w[1]); return (f.a[:, i, 2] > 0) | (f.L[:, i] >= 6)
    if w[0] == '%':
        k = w[1:]; ok = {'nv': not x['vu'], 'vu': x['vu'], 'fav': not x['vu'] and x['vt'], 'unf': x['vu'] and not x['vt'], 'ph': x['ph'], 'mini': x['nt'][0] <= 10}.get(k)
        if k.startswith('pos'): ok = str(x['pos']) in k[3:]
        return np.full(f.n, bool(ok))
    if w[0] == '=': return rng(f.p, x[w[1:]])
    if w in ('gc', 'ic', 'wc'): g = max(11, 25 - x['wb'][0]); return f.p >= g if w == 'gc' else rng(f.p, (g - 2, g - 1)) if w == 'ic' else f.p < g - 2
    if w in ('gn', 'in', 'wn'): g = 25 - x['nt'][0] if x['nt'][1] - x['nt'][0] < 3 else 26 - x['nt'][0] - 1; return f.p >= g if w == 'gn' else rng(f.p, (g - 2, g - 1)) if w == 'in' else f.p < g - 2
    if w[0] == '@':
        k = w[1:]; S = f.sh
        if k == 'bal': return f.bal
        if k == 'unb': return ~f.bal
        if k == 'semi': return (S[:, 3] >= 2) & (S[:, 0] <= 6)
        if k == 'x': return S[:, 3] <= 1
        if k == '4333': return S[:, 0] == 4 if False else (S[:, 0] == 4) & (S[:, 1] == 3)
        if k == '44': return (S[:, 1] >= 4)
        if k == 'any': return np.ones(f.n, bool)
        if k == 'no': return np.zeros(f.n, bool)
        if k == '3s': return (S[:, 2] >= 4)
        if k == '55': return (S[:, 1] >= 5)
        if k == '64': return (S[:, 0] >= 6) & (S[:, 1] == 4)
        if k == '1s': return (S[:, 1] <= 3)
        if k == 'op': return (f.p >= 12) | ((f.p >= 10) & (f.t >= 20)) | ((f.p == 11) & (S[:, 0] >= 6))
        if k == 'sg': return (f.p >= 23) | ((f.p >= 20) & (f.t >= 31)) | ((f.p >= 18) & (S[:, 0] >= 6) & (f.t >= 30) & (f.k >= 7))
    if w == 'Gc': return f.good[:, 3]
    if len(w) == 2 and w[1] in SU:
        i = SU.index(w[1])
        if w[0] == 'x': return f.L[:, i] <= 1
        if w[0] == 'v': return f.L[:, i] == 0
        if w[0] == 'g': return f.good[:, i]
        if w[0] == 'e': return f.stop[:, i]
        if w[0] == 'l': return (f.L[:, i] >= 7) & (f.top3[:, i] == 3)          # solid
    raise ValueError(w)
def box(f, e, x):
    out = np.zeros(f.n, bool)
    for alt in e.split(' / '):
        r = np.ones(f.n, bool)
        for w in alt.split(): r = r & term(f, w, x)
        out |= r
    return out
def show(h):
    return ' '.join('SHDC'[i] + ''.join('AKQJT98765432'[j] for j in range(13) if h[13 * i + j]) for i in range(4))
