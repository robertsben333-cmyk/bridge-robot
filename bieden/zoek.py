"""Search on top of the learned net: for each close call of ours, deal the hidden hands again (weighted by how well every call so far fits
them), bid each layout out for the likely calls with the nets of all four players, and take the best. python zoek.py NET A B out.pkl [options]"""
import sys, time, pickle, numpy as np, torch
import rl; from rl import *
Z = dict(K=1500, n=96, top=4, pmin=.01, sure=.98, prior=.15, se=.5, hon=-1., hc=-1., foe=0)          # foe=1: the opponents think as well, with BEN's net at all four seats
def step(T, r, mine, net, ben, book):
    """logits masked for rows r and the forced calls"""
    p = T.t % 4; x = obs(T.X[p][r], T.A[r], T.t); st = pick(T.st[p], r); lo, new, _ = (net if mine else ben)(x, st); put(T.st[p], r, new); L = T.legal(r); fc = torch.zeros(len(r), dtype=torch.long)
    if mine and book: f, ok = book.one(T, r); fc = torch.from_numpy(f); L2 = L & torch.from_numpy(ok); L = torch.where(L2.any(1, keepdim=True), L2, L)
    if mine and O['hon']: L = T.honest(r, x, L) | (L & torch.from_numpy(book.art) if book else torch.zeros_like(L))
    return torch.log_softmax(lo.masked_fill(~L, -1e9), 1), fc
def replay(H, vul, A, ours, net, ben, book, me):
    """bid the given calls on every layout; log weight = how likely the others' calls are"""
    n = len(H); T = Table(H, vul); w = torch.zeros(n); r = torch.arange(n)
    if book: book.start(T)
    for c in A:
        p = T.t % 4; mine = p % 2 == ours; lp, fc = step(T, r, mine, net, ben, book)
        if p != me:
            if mine: w += torch.where(fc == 0, (.003 + .997 * lp[:, c].exp()).log(), torch.where(fc == c, 0., -9.))
            else: q = (2 * lp).exp(); w += (.003 + .997 * q[:, c] / q.sum(1)).log()
        T.put(r, torch.full((n,), c)); T.t += 1
    return T, w
def finish(T, net, ben, book, ours):
    while T.live.any() and T.t < 60:
        r = T.live.nonzero()[:, 0]; lp, fc = step(T, r, T.t % 4 % 2 == ours, net, ben, book); T.put(r, torch.where(fc > 0, fc, lp.argmax(1))); T.t += 1
    return T
def think(A, hand, vul, ours, cand, net, ben, book, pair, g):
    """cand: calls with log chances; expected IMPs relative to the first"""
    me = len(A) % 4; K = Z['K'] if any(c != 2 for c in A) else 4 * Z['n']; rest = (hand == 0).nonzero()[:, 0]; o = torch.rand(K, 39, generator=g).argsort(1); H = torch.zeros(K, 4, 52, dtype=torch.int8); H[:, me] = hand
    for i, q in enumerate([(me + 1) % 4, (me + 2) % 4, (me + 3) % 4]): H[:, q].scatter_(1, rest[o[:, 13 * i:13 * i + 13]], 1)
    T, w = replay(H, vul[None].expand(K, 2), A, ours, net, ben, book, me); w = torch.softmax(w, 0); u = (torch.rand(1, generator=g) + torch.arange(Z['n'])) / Z['n']; j = torch.searchsorted(w.cumsum(0), u).clamp(max=K - 1); m = len(cand); n = Z['n']
    # our own state is the same on every row, so the forced-call flags are too
    U = take(T, book, j.repeat(m)); P = tricks(pair, H[j]); c = torch.tensor([x for x, _ in cand]).repeat_interleave(n); r = torch.arange(n * m); p = U.t % 4; st = pick(U.st[p], r); x = obs(U.X[p], U.A, U.t); put(U.st[p], r, net(x, st)[1]); O['hon'] and U.honest(r, x, U.legal(r)); U.put(r, c); U.t += 1; finish(U, net, ben, book, ours)
    V = U.score(P.repeat(m, 1, 1, 1)).view(m, n) * (1 if ours == 0 else -1); D = impt(V - V[:1]); return D.mean(1), D.std(1) / n ** .5
@torch.inference_mode()
def bid(H, vul, ours, net, ben, book, pair, g, log):
    """one auction, hands (4,52) from the dealer"""
    T = Table(H[None], vul[None]); bk = book; r = torch.arange(1); Fs = None
    while T.live.any() and T.t < 60:
        p = T.t % 4; mine = p % 2 == ours
        if bk: bk.start(T)
        lp, fc = step(T, r, mine, net, ben, book); q = lp[0]; c = int(fc[0]) or int(q.argmax())
        if (mine or Z['foe']) and not fc[0] and q.max().exp() < Z['sure']:
            k = [i for i in q.argsort(descending=True)[:Z['top']].tolist() if q[i].exp() > Z['pmin']]
            if len(k) > 1:
                kk = [(i, q[i]) for i in k]; h = O['hon']
                if mine: m, se = think(T.A[0, :T.t].tolist(), H[p], vul, ours, kk, net, ben, book, pair, g)
                else: O['hon'] = 0.; m, se = think(T.A[0, :T.t].tolist(), H[p], vul, p % 2, kk, ben, ben, None, pair, g); O['hon'] = h
                u = m - Z['se'] * se + Z['prior'] * (q[k] - q[k[0]]); c2 = k[int(u.argmax())]; mine and log.append((T.t, CALL[c], CALL[c2], round(float(m[k.index(c2)]), 2))); c = c2
        T.put(r, torch.tensor([c])); T.t += 1
    return T
def play(path, a, b):
    torch.set_num_threads(1); net = Bidder(); ben = Bidder(); z = torch.load(path); net.load_state_dict({k: v.float() for k, v in z['net'].items()}); rl.O.update(sys=z['opt']['sys'], hon=Z['hon'] if Z['hon'] >= 0 else z['opt'].get('hon', 0.), dfn=z['opt'].get('dfn', 0), full=z['opt'].get('full', 0), hc=Z['hc'] if Z['hc'] >= 0 else z['opt'].get('hc', 0)); book = Book() if rl.O['sys'] else None; H, v, own = fixed(a, b); pair = Pair(); out = []
    for j in range(b - a):
        i = a + j; d = i % 4; L = []
        for side in (0, 1):
            t0 = time.time(); log = []; q = bid(H[j], v[j], (side - i) % 2, net, ben, book, pair, torch.Generator().manual_seed(i), log); c = [CALL[x] for x in q.A[0].tolist() if x]; tp = int(q.top[0]); con = None if tp < 0 else (BIDS[tp], int(q.dbl[0]), (int(q.first[0, q.who[0] % 2, tp % 5]) + d) % 4)
            st = [f'({x})' if (d + z - side) % 2 else x for z, x in enumerate(c)]
            while st and st[0] in ('P', '(P)'): st.pop(0)
            L.append(dict(calls=c, src='N' * len(c), notes=[str(log)] + [''] * (len(c) - 1), con=con, key='-'.join(x for x in st if x != '(P)') or 'open', t=time.time() - t0))
        out.append(dict(k=i, own=own[j].astype(np.uint8), dealer=d, vul=(i // 4 % 2, i // 8 % 2), T=L))
    return out
if __name__ == '__main__':
    for x in filter(None, (sys.argv[5] if len(sys.argv) > 5 else '').split(',')): k, v = x.split('='); Z[k] = type(Z[k])(float(v))
    from match import grade, report; B = grade(play(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))); pickle.dump(B, open(sys.argv[4], 'wb')); report(B)
