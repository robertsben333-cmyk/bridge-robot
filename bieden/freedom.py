"""How much is there to win by leaving the system call? python freedom.py NET A B out.pkl
At each of our calls: deal the hidden hands again so that they fit the auction, bid the deal out for the system call and for the alternatives
(partner goes on reading every call by the system), pick the best on one half of the layouts and value it on the other half."""
import sys, time, pickle, numpy as np, torch
import rl; from rl import *
import zoek; rl.KEEP = 6000; import ctypes, gc; trim = ctypes.CDLL("libc.so.6").malloc_trim
from logic import Sum, SU
N = 96; K0 = 5000
def replay(H, vul, A, ours, net, ben, book, me, g, M):
    """particle filter over whole deals: weigh by every call the others made, keep M that fit"""
    T = Table(H, vul); w = torch.zeros(len(H)); book.start(T); uid = torch.arange(len(H))
    for c in A:
        p = T.t % 4; mine = p % 2 == ours; n = T.n; r = torch.arange(n)
        if p == me:                       # our own hand is the same everywhere: once is enough
            x = obs(T.X[p][:1], T.A[:1], T.t); new = net(x, pick(T.st[p], r[:1]))[1]; put(T.st[p], r, [(h.expand(n, -1), q.expand(n, -1)) for h, q in new])
            if O['hon']: new = plain()(x, pick(T.st[4 + p], r[:1]))[1]; put(T.st[4 + p], r, [(h.expand(n, -1), q.expand(n, -1)) for h, q in new])
        else:
            if mine:                      # the box first: hands it rules out need no net
                f, _ = book.one(T, r); f = torch.from_numpy(f); bad = (f > 0) & (f != c)
                if bad.any() and not bad.all(): j = (~bad).nonzero()[:, 0]; T = take(T, book, j); w = w[j]; uid = uid[j]; n = T.n; r = torch.arange(n)
            lp, fc = zoek.step(T, r, mine, net, ben, book)
            if mine: w = w + torch.where(fc == 0, (.003 + .997 * lp[:, c].exp()).log(), torch.where(fc == c, 0., -9.))
            else: w = w + (.01 + .99 * lp[:, c].exp()).log()
        T.put(r, torch.full((n,), c)); T.t += 1
        if T.n > M: k = torch.softmax(w, 0); u = (torch.rand(1, generator=g) + torch.arange(M)) / M; j = torch.searchsorted(k.cumsum(0), u).clamp(max=n - 1); T = take(T, book, j); uid = uid[j]; w = torch.zeros(M)
    k = torch.softmax(w, 0); z = torch.zeros(len(H)).index_add_(0, uid, k); return T, k, float(1 / (z ** 2).sum()), uid
def sample(A, hand, vul, ours, net, ben, book, g, me):
    X0 = book.X, book.vul
    for K in (4000, 12000):
        book.X, book.vul = X0; rest = (hand == 0).nonzero()[:, 0]; o = torch.rand(K, 39, generator=g).argsort(1); H = torch.zeros(K, 4, 52, dtype=torch.int8); H[:, me] = hand
        for i, q in enumerate([(me + 1) % 4, (me + 2) % 4, (me + 3) % 4]): H[:, q].scatter_(1, rest[o[:, 13 * i:13 * i + 13]], 1)
        T, w, ess, uid = replay(H, vul[None].expand(K, 2), A, ours, net, ben, book, me, g, 800 if K == 4000 else 2000)
        if K == 4000: e0 = ess
        if ess >= 40 or all(c == 2 for c in A): break
    J = []                                # the two halves share no layout, so that picking and valuing stay apart
    for h in (0, 1):
        q = w * (uid % 2 == h); q = q if q.sum() > 0 else w; q = q / q.sum(); u = (torch.rand(1, generator=g) + torch.arange(N // 2)) / (N // 2); J.append(torch.searchsorted(q.cumsum(0), u).clamp(max=T.n - 1))
    j = torch.cat(J); return T, T.H, j, e0, ess
def cands(T, sysc, base0, raw):
    L = T.legal(torch.arange(1))[0]; c = [sysc]; 
    def add(x):
        if 0 <= x < 40 and L[x] and x not in c: c.append(x)
    add(base0)
    for i in raw.argsort(descending=True)[:4].tolist(): add(i)
    add(2); add(3)
    if sysc >= 5: add(sysc + 5)
    p = T.t % 4
    if T.t >= 2 and (z := int(T.A[0, T.t - 2])) >= 5 and T.top[0] >= 0: # raise partner's suit
        for l in range(35):
            if l % 5 == (z - 5) % 5 and l > int(T.top[0]): add(l + 5); add(l + 10); break
    return c[:9]
@torch.inference_mode()
def main(path, a, b, out):
    torch.set_num_threads(1); net = Bidder(); ben = Bidder(); z = torch.load(path, map_location='cpu'); net.load_state_dict({k: v.float() for k, v in z['net'].items()}); [rl.O.update({k: z['opt'].get(k, 0)}) for k in ('sys', 'hon', 'dfn', 'full', 'hc', 'slk', 'ev', 'dst')]; book = Book(); H, v, own = fixed(a, b); pair = Pair(); res = []; t0 = time.time(); slk = rl.O['slk']
    for j in range(b - a):
        i = a + j; side = i % 2; ours = (side - i) % 2; g = torch.Generator().manual_seed(i); T = Table(H[j:j + 1], v[j:j + 1]); book.start(T); r = torch.arange(1); X0 = (book.X, book.vul)
        while T.live.any() and T.t < 40:
            p = T.t % 4; mine = p % 2 == ours; book.X, book.vul = X0
            if not mine: lp, fc = zoek.step(T, r, False, net, ben, None); T.put(r, lp.argmax(1)); T.t += 1; continue
            x = obs(T.X[p], T.A, T.t); lo, _, _ = net(x, pick(T.st[p], r)); rl.O['slk'] = 0.; f, ok = book.one(T, r); rl.O['slk'] = slk; L = T.legal(r); L2 = L & torch.from_numpy(ok); L2 = L2 if L2.any() else L; b0 = int(f[0]) or int(lo.masked_fill(~L2, -1e9).argmax()); raw = torch.softmax(lo.masked_fill(~L, -1e9), 1)[0]
            lp, fc = zoek.step(T, r, True, net, ben, book); s = int(fc[0]) or int(lp.argmax()); fits = int((lp[0] > -30).sum()); miss = bool(book.far[0])
            A = T.A[0, :T.t].tolist(); fi = next((q for q, c in enumerate(A) if c != 2), len(A)); S = book.state(((T.t - fi) % 2, fi, int(X0[1][0, p % 2]), int(X0[1][0, 1 - p % 2]), tuple(A[fi:])))
            c = cands(T, s, b0, raw)
            tt = time.time(); Tk, HH, js, e0, ess = sample(A, H[j, p], v[j], ours, net, ben, book, g, p)
            m = len(c); U = take(Tk, book, js.repeat(m)); P = tricks(pair, HH[js]); rr = torch.arange(N * m); q = U.t % 4; st = pick(U.st[q], rr); xx = obs(U.X[q], U.A, U.t); new = net(xx, st)[1]; put(U.st[q], rr, new); hon = U.honest(rr, xx, U.legal(rr)) if O['hon'] else U.legal(rr); hon = hon.view(m, N, 40)[0, 0]; U.put(rr, torch.tensor(c).repeat_interleave(N)); U.t += 1; zoek.finish(U, net, ben, book, ours)
            V = U.score(P.repeat(m, 1, 1, 1)).view(m, N) * (1 if ours == 0 else -1); D = impt(V - V[:1]).numpy(); keep = [z for z in range(m) if z < 2 or hon[c[z]] or c[z] == 2]
            ME = Sum(S.box[S.t % 4]); PA = Sum(S.box[(S.t + 2) % 4]); w = lambda Q: (Q.p[0], Q.p[1], *[Q.lo[y] for y in SU], *[Q.hi[y] for y in SU])
            res.append(dict(k=i, t=T.t, calls=[CALL[q] for q in A], first=fi, sys=CALL[s], base0=CALL[b0], forced=int(fc[0]) > 0, fits=fits, miss=miss, c=[CALL[c[z]] for z in keep], D=D[keep].astype(np.int8), e0=e0, ess=ess, raw=raw.numpy()[[c[z] for z in keep]], gf=S.gf, fc=S.fc, Q=S.Q, Tr=S.T, last=S.last, lw=None if S.lw is None else (S.lw - S.t) % 4, dbl=S.dbl, me=w(ME), pa=w(PA), hand=H[j, p].numpy(), vul=(int(X0[1][0, p % 2]), int(X0[1][0, 1 - p % 2])), s=time.time() - tt, judge=S.judge()))
            T.put(r, torch.tensor([s])); T.t += 1
        pickle.dump(res, open(out, 'wb'))
        gc.collect(); trim(0)
        if j % 5 == 0: print(j, len(res), f'{time.time() - t0:.0f}s', flush=True)
main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
