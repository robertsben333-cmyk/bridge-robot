"""One call at a time, for playing at the table. Only public knowledge plus the own hand goes in.
    r = Robot('nets/h0.pt'); r.call(hand, vul, auction) -> dict(call=..., why=..., options=[(call, chance), ...])
hand: 'AKQ2.J54.K3.A987' (spades.hearts.diamonds.clubs, T for ten) or 52 zeros and ones, spades first, ace first
vul: (dealer's side, other side); auction: calls from the dealer on, 'P' 'X' 'XX' '1N' '4S'; the next to call is the owner of the hand
style 'system': the boxes plus the learned net; 'ben': BEN's net. simulate: also bid out sampled layouts for close calls (about 0.1-1 s)"""
import numpy as np, torch
import rl, zoek; from rl import *
ORD = 'AKQJT98765432'
def cards(h):
    if not isinstance(h, str): return torch.tensor(np.asarray(h), dtype=torch.int8)
    v = torch.zeros(52, dtype=torch.int8)
    for i, s in enumerate(h.replace('10', 'T').split('.')):
        for c in s:
            if c != '-': v[13 * i + ORD.index(c)] = 1
    assert v.sum() == 13, 'a hand needs 13 cards'; return v
def key_of(A, t, p):
    a = A[:t]; f = next((i for i, c in enumerate(a) if c != 2), t); return '-'.join(CALL[c] if (f + j - p) % 2 == 0 else f'({CALL[c]})' for j, c in enumerate(a[f:]) if c != 2 or (f + j - p) % 2 == 0) or 'open'
class Robot:
    def __init__(s, net, hc=1, seed=0):
        z = torch.load(net, map_location='cpu'); s.net = Bidder(); s.net.load_state_dict({k: v.float() for k, v in z['net'].items()}); s.net.requires_grad_(False); s.ben = Bidder().requires_grad_(False); s.pair = Pair(); s.g = torch.Generator().manual_seed(seed)
        s.opt = dict(sys=1, hon=z['opt'].get('hon', .01) or .01, hc=hc, dfn=z['opt'].get('dfn', 0)); O.update(s.opt); s.book = Book()
    def meaning(s, auction):
        """what the last call shows by the boxes: [(condition, note)], empty when no box covers it"""
        A = [ID(c) for c in auction]; t = len(A) - 1; return [(e, n) for c, e, f, n in s.book.N.get(key_of(A, t, t % 4), []) if ID(c) == A[t]]
    @torch.inference_mode()
    def call(s, hand, vul, auction, style='system', simulate=True):
        A = [ID(c) for c in auction]; t = len(A); me = t % 4; mine = style == 'system'; O.update(s.opt); O['hon'] = s.opt['hon'] if mine else 0.
        h = cards(hand); H = torch.zeros(1, 4, 52, dtype=torch.int8); H[0, me] = h; v = torch.tensor([[int(x) for x in vul]]); T = Table(H, v); r = torch.arange(1); book = s.book if mine else None
        if book: book.start(T)
        for c in A:
            p = T.t % 4
            if p == me: zoek.step(T, r, mine, s.net, s.ben, book)
            elif mine and p % 2 == me % 2:       # partner's call: forcing when every box for it says so
                F = [f for x, e, f, n in book.N.get(key_of(A, T.t, p), []) if ID(x) == c]; book.fl[0][T.t] = 'f' if F and all('f' in f for f in F) else ''
            assert bool(T.legal(r)[0, c]), f'{CALL[c]} is not legal here'; T.put(r, torch.tensor([c])); T.t += 1
        assert bool(T.live[0]), 'the auction is over'
        lp, fc = zoek.step(T, r, mine, s.net, s.ben, book); q = lp[0]; k = [i for i in q.argsort(descending=True)[:4].tolist() if q[i].exp() > .01]; opts = [(CALL[i], round(float(q[i].exp()), 3)) for i in k]
        if fc[0]: return dict(call=CALL[int(fc[0])], why='box', options=[(CALL[int(fc[0])], 1.)])
        c, why = k[0], 'net'
        if simulate and len(k) > 1 and q.max().exp() < zoek.Z['sure']:
            m, se = zoek.think(A, h, v[0], me % 2, [(i, q[i]) for i in k], s.net if mine else s.ben, s.ben, book, s.pair, s.g); u = m - zoek.Z['se'] * se + zoek.Z['prior'] * (q[k] - q[k[0]]); c = k[int(u.argmax())]; why = 'simulation'; opts = [(a, b, round(float(x), 2)) for (a, b), x in zip(opts, m)]
        return dict(call=CALL[c], why=why, options=opts)
