"""Learn to bid from results. Our pair starts as BEN's bidding net and is trained on the IMPs it wins against BEN, millions of auctions.
Where the boxes prescribe a call they are followed; the net learns every other call, and what partner's box calls mean.
python rl.py train SECONDS OUT [options]    python rl.py play NET A B out.pkl [options]     options: sys=1,batch=4096,lr=1e-4,..."""
import copy, sys, time, os, pickle, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from bieding import Biednet
from engine import SI, TAB, BIDS, IMPS, imp, rank, Rules, OPT
from hand import F, box
from pairnet import Pair, HERE
O = dict(sys=1, batch=4096, lr=1e-4, ep=2, mb=8, clip=.15, ent=.003, kl=0., mix=.3, seed=0, thr=4, comp=1, force=1, hon=0., co=0, dfn=0, hc=0, br=0., slk=0., ev=0, dst=0, pg=1., brk=4, full=1, init='', opp='')
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); torch.set_default_device(DEV)          # everything below lives there; the boxes stay on the CPU
ID = lambda c: 2 if c == 'P' else 3 if c == 'X' else 4 if c == 'XX' else 5 + rank(c)
CALL = ['', '', 'P', 'X', 'XX'] + BIDS; TABt = torch.from_numpy(np.stack([np.stack([TAB[v, x] for x in (0, 1)]) for v in (0, 1)]).astype(np.float32)).to(DEV); SIt = torch.from_numpy(np.asarray(SI)).to(DEV); IMt = torch.from_numpy(np.asarray(IMPS, np.float32)).to(DEV)
class Bidder(nn.Module):
    """BEN's bidding net with trainable weights, one turn at a time: state is a list of (h, c)"""
    def __init__(s):
        super().__init__(); s.p = nn.ParameterList(); s.k = []
        for l in Biednet().L: s.k.append(l[0]); w = l[2:] if l[0] == 'lstm' and not torch.is_tensor(l[1]) else l[1:]; [s.p.append(nn.Parameter(x.clone().float().to(DEV))) for x in w]
    def forward(s, x, st):
        j = 0; o = []; q = 0
        for k in s.k:
            if k == 'lstm':
                W, U, b = s.p[j:j + 3]; j += 3; h, c = st[q]; q += 1; i, f, g, u = (x @ W + h @ U + b).chunk(4, 1); c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g); h = torch.sigmoid(u) * torch.tanh(c); x = h; o.append((h, c))
            elif k == 'bn': x = x * s.p[j] + s.p[j + 1]; j += 2
            else: return x @ s.p[j] + s.p[j + 1], o, x
def zero(n): return [(torch.zeros(n, 256), torch.zeros(n, 256)) for _ in range(3)]
def pick(st, r): return [(h[r], c[r]) for h, c in st]
def put(st, r, new):
    for (h, c), (a, b) in zip(st, new): h[r] = a; c[r] = b
def base(H, vu, vt):
    n = len(H); h = H.view(n, 4, 13).float(); X = torch.zeros(n, 33); X[:, :2] = 1; X[:, 2] = vu; X[:, 3] = vt; X[:, 4] = ((h[:, :, :4] @ torch.tensor([4., 3, 2, 1])).sum(1) - 10) / 4; X[:, 5:9] = (h.sum(2) - 3.25) / 1.75; X[:, 9:33] = torch.cat([h[:, :, :5], h[:, :, 5:].sum(2, keepdim=True)], 2).view(n, 24); return X
def obs(B, A, t): return torch.cat([B] + [Fn.one_hot(A[:, t - q] if t >= q else torch.zeros(len(A), dtype=torch.long), 40).float() for q in (4, 3, 2, 1)], 1)
class Table:
    """n auctions at once, hands (n,4,52) in order from the dealer, vul (n,2) for dealer's side and the other"""
    def __init__(s, H, vul):
        n = len(H); s.H, s.vul, s.n = H, vul, n; s.A = torch.zeros(n, 64, dtype=torch.long); s.top = torch.full((n,), -1); s.who = torch.zeros(n, dtype=torch.long); s.dbl = torch.zeros(n, dtype=torch.long); s.ps = torch.zeros(n, dtype=torch.long); s.first = torch.full((n, 2, 5), -1); s.live = torch.ones(n, dtype=torch.bool); s.t = 0
        s.X = [base(H[:, p], vul[:, p % 2], vul[:, 1 - p % 2]) for p in range(4)]; s.st = [zero(n) for _ in range(8 if O['hon'] else 4)]; s.K = torch.arange(35); s.opener = torch.full((n,), -1)      # st 4..7: BEN's own reading, for hon
    def legal(s, r):
        p = s.t % 4; L = torch.zeros(len(r), 40, dtype=torch.bool); L[:, 5:] = s.K[None] > s.top[r][:, None]; L[:, 2] = True; b = s.top[r] >= 0; o = (s.who[r] - p) % 2 == 1; L[:, 3] = b & o & (s.dbl[r] == 0); L[:, 4] = b & ~o & (s.dbl[r] == 1); return L
    def put(s, r, c):
        w = s.t % 4; s.A[r, s.t] = c; b = c >= 5; q = r[b]; s.top[q] = c[b] - 5; s.who[q] = w; s.dbl[q] = 0; k = s.top[q] % 5; f = s.first[q, w % 2, k] < 0; s.first[q[f], w % 2, k[f]] = w; s.dbl[r[c == 3]] = 1; s.dbl[r[c == 4]] = 2; s.ps[r] = torch.where(c == 2, s.ps[r] + 1, 0); s.live[r] = s.ps[r] < torch.where(s.top[r] >= 0, 3, 4); z = (s.opener[r] < 0) & (c != 2); s.opener[r[z]] = w
    def honest(s, r, x, L):
        p = s.t % 4; l0, new, _ = plain()(x, pick(s.st[4 + p], r)); put(s.st[4 + p], r, new); q = torch.softmax(l0.masked_fill(~L, -1e9), 1); th = (s.opener[r] >= 0) & ((s.opener[r] - p) % 2 == 1)
        if O['hc']: th = (s.A[r][:, (p + 1) % 2:s.t:2] > 2).any(1)          # as soon as they have made a call, whoever opened
        return L & (~th[:, None] | (q >= O['hon']) | (q >= q.max(1, keepdim=True).values))
    def score(s, P):
        """expected score for the dealer's side. P (n,4 declarers,5 strains,14)"""
        a = torch.arange(s.n); tp = s.top.clamp(min=0); d = s.first[a, s.who % 2, tp % 5].clamp(min=0); T = P[a, d, SIt[tp]]; v = (T * TABt[s.vul[a, d % 2].long(), s.dbl.clamp(max=1), tp]).sum(1); v = torch.where(s.dbl == 2, v * 1.6, v); return torch.where(s.top < 0, 0., torch.where(d % 2 == 0, v, -v))
@torch.no_grad()
def tricks(pair, H): pair.m.to(DEV); return torch.stack([pair.m(H[:, d].float(), H[:, (d + 2) % 4].float()).softmax(-1) for d in range(4)], 1)
def impt(x): return torch.sign(x) * torch.searchsorted(IMt, x.abs(), right=True).float()
KEEP = 200000
class Book:
    """the meanings of all calls (logic.py), for many auctions at once"""
    def __init__(s):
        import system; s.N = system.NODE
        if O['comp']: import compete; compete.on()
        if O['dfn']: import defend; defend.on()
        if O['full']: import more; more.on()
        import logic, lang; lang.EV = lang.BORDER = int(O['ev']); lang.DST = int(O['dst']); from lang import phi, NAMES; s.L, s.phi = logic, phi; logic.ROOT.clear(); logic.State.cc.clear(); s.S = {}; s.w = np.array([1. if k in ('p', 'f', 't', 'u') or k[0] in 'pf' and len(k) == 2 else 4. if k == 'k' else 3. for k in NAMES])
    def start(s, T): s.X = [s.phi(T.H[:, p].cpu().numpy()).astype(np.int8) for p in range(4)]; s.vul = T.vul.cpu().numpy().astype(int); s.st = None
    def state(s, k):
        z = s.S.get(k)
        if z is None:
            side, f, vu, vt, a = k
            z = s.S[k] = s.L.state([CALL[c] for c in a], f, vu, vt, side)
        return z
    def one(s, T, r):
        """rows r (all at the same turn): forced call id or 0, and a mask of the calls the net may choose from"""
        if len(s.S) > KEEP: s.S.clear(); s.L.State.cc.clear(); s.L.ROOT.clear(); s.L.State.bank = s.L.Bank()      # never halfway: the packs of one turn share a bank
        p = T.t % 4; A = T.A[r, :T.t].cpu().numpy(); n = len(r); R = r.cpu().numpy(); G = {}; vu = s.vul[R, p % 2]; vt = s.vul[R, 1 - p % 2]; nz = A != 2; f = np.where(nz.any(1), nz.argmax(1), T.t) if T.t else np.zeros(n, int); K = np.zeros(n, int); P = []
        for i in range(n):
            k = (int(T.t - f[i]) % 2, int(f[i]), int(vu[i]), int(vt[i]), A[i, f[i]:].tobytes()); j = G.get(k)
            if j is None: j = G[k] = len(P); P.append(s.state((*k[:4], tuple(A[i, f[i]:].tolist()))).pack())
            K[i] = j
        # one line per (auction, row, alternative)
        ln = np.array([len(q[3]) for q in P]); lr = np.array([len(q[0]) for q in P]); al = np.concatenate([q[3] for q in P]); st = np.concatenate([q[4][:-1] for q in P]); C = np.concatenate([q[0] for q in P]); q_ = np.concatenate([q[1] for q in P]); ar = np.concatenate([q[2] for q in P]); oa = np.concatenate([[0], ln.cumsum()]); oR = np.concatenate([[0], lr.cumsum()]); st = st + np.repeat(oa[:-1], lr)
        W = ln[K]; tot = W.sum(); h = np.repeat(np.arange(n), W); base = np.repeat(np.concatenate([[0], W.cumsum()[:-1]]), W); ia = al[np.repeat(oa[K], W) + np.arange(tot) - base]
        B = s.L.State.bank; X = s.X[p][R]; hit = np.zeros(tot, bool)
        for z in range(0, tot, 200000): v = X[h[z:z + 200000]]; j = ia[z:z + 200000]; hit[z:z + 200000] = ((v >= B.lo[j]) & (v <= B.hi[j])).all(1)
        V = lr[K]; nr = V.sum(); hr = np.repeat(np.arange(n), V); br = np.repeat(np.concatenate([[0], V.cumsum()[:-1]]), V); ir = np.repeat(oR[K], V) + np.arange(nr) - br; start = st[ir] - np.repeat(oa[K], V) + np.repeat(np.concatenate([[0], W.cumsum()[:-1]]), V)
        ok_r = np.logical_or.reduceat(hit, start) if nr else np.zeros(0, bool); cr, qr, ax = C[ir], q_[ir], ar[ir]; out = np.zeros(n, int)
        # the first row that fits decides; optional rows before it leave the choice open between those calls and that one
        j0 = np.full(n, nr); j = np.flatnonzero(ok_r & ~qr)[::-1]; j0[hr[j]] = j; ok_r &= np.arange(nr) <= j0[hr]; opt = np.zeros(n, bool); opt[hr[ok_r & qr]] = True; z = (j0 < nr) & ~opt; out[z] = cr[j0[z]]
        ban = np.stack([q[6] for q in P])[K]; ok = ~ban; j = ok_r; ok[hr[j], cr[j]] = True; s.art = np.zeros((n, 40), bool); j = ok_r & ax; s.art[hr[j], cr[j]] = True; fc = np.array([q[5] for q in P])[K]
        # once both sides bid, a hand close to a natural box may use it too: judgement, the meaning stays the same
        if O['slk'] and nr and (z := ((ju := np.array([int(q[7]) for q in P])[K]) > 0) & (out == 0)).any():
            e = np.flatnonzero(z[h]); v = X[h[e]].astype(np.int16); j = ia[e]; D = (np.maximum(np.maximum(B.lo[j].astype(np.int16) - v, v - B.hi[j]), 0) * s.w).sum(1); dr = np.full(nr, 9999.); np.minimum.at(dr, np.repeat(np.arange(nr), np.diff(np.append(start, tot)))[e], D); j = z[hr] & ~ax & (dr <= np.where(ju[hr] == 2, 3., O['slk'])) & ((ju[hr] < 2) | qr); ok[hr[j], cr[j]] = True
        s.miss = ~(ok & (np.arange(40) > 1)).any(1);
        # a hand that fits no box takes the calls whose boxes are nearest
        if (z := ~ok[:, 2:].any(1) & (out == 0)).any() and nr:
            e = np.flatnonzero(z[h]); v = X[h[e]].astype(np.int16); j = ia[e]; D = (np.maximum(np.maximum(B.lo[j].astype(np.int16) - v, v - B.hi[j]), 0) * s.w).sum(1); rowof = np.repeat(np.arange(nr), np.diff(np.append(start, tot)))[e]; dr = np.full(nr, 9999.); np.minimum.at(dr, rowof, D); dr[(cr == 2) & fc[hr]] = 9998; m = np.full(n, 9999.); np.minimum.at(m, hr, dr); j = z[hr] & (dr <= m[hr] + .5) & (dr < 9999); ok[hr[j], cr[j]] = True; j &= ax; s.art[hr[j], cr[j]] = True
        s.far = z
        if (z := ~ok[:, 2:].any(1) & (out == 0)).any(): ok[z] = True
        return out, ok
BASE = []
def plain():
    if not BASE: BASE.append(Bidder().requires_grad_(False))
    return BASE[0]
def run(H, vul, ours, net, ben, book, rng, greedy=False, mix=0., rec=None, rec2=None, br=None):
    """bid all auctions. ours (n,): 0 dealer's side, 1 the other, 2 nobody. hon: when they open, our calls must be ones BEN itself would
    consider with that hand (at least this chance), so that the net cannot win by calls that mislead"""
    T = Table(H, vul); n = T.n; soft = torch.rand(n, generator=rng) < mix
    if book: book.start(T)
    return go(T, ours, net, ben, book, rng, greedy, soft, rec, rec2, br)
def go(T, ours, net, ben, book, rng, greedy, soft, rec=None, rec2=None, br=None):
    while T.live.any() and T.t < 60:
        p = T.t % 4; a = T.live.nonzero()[:, 0]; me = ours[a] == p % 2; act = []
        for mine, r in ((True, a[me]), (False, a[~me])):
            if not len(r): continue
            x = obs(T.X[p][r], T.A[r], T.t); st = pick(T.st[p], r); lo, new, h = (net if mine else ben)(x, st); put(T.st[p], r, new); L = T.legal(r)
            if not mine and rec2 is not None:
                lp = torch.log_softmax(lo.masked_fill(~L, -1e9), 1); c = torch.multinomial(lp.exp(), 1, generator=rng)[:, 0]; rec2.append((T.t, r, x, L, c, lp.gather(1, c[:, None])[:, 0], torch.ones(len(r), dtype=torch.bool)))
            elif not mine:
                q = lo.masked_fill(~L, -1e9); c = q.argmax(1); z = soft[r]
                if z.any(): c[z] = torch.multinomial(torch.softmax(q[z] * 1.5, 1), 1, generator=rng)[:, 0]
            else:
                fc = None
                if book: fc, ok = book.one(T, r); fc = torch.from_numpy(fc).to(DEV); L2 = L & torch.from_numpy(ok).to(DEV); L = torch.where(L2.any(1, keepdim=True), L2, L); art = torch.from_numpy(book.art).to(DEV)
                if O['hon']: L = T.honest(r, x, L) | (L & art if book else torch.zeros_like(L))
                lp = torch.log_softmax(lo.masked_fill(~L, -1e9), 1); c = lp.argmax(1) if greedy else torch.multinomial(lp.exp(), 1, generator=rng)[:, 0]; free = torch.ones(len(r), dtype=torch.bool)
                if fc is not None: free = fc == 0; c = torch.where(free, c, fc)
                if rec is not None: rec.append((T.t, r, x, L, c, lp.gather(1, c[:, None])[:, 0], free))
                if br is not None: branch(T, r, lp, free, ours, net, ben, book, rng, br)
            act.append((r, c))
        for r, c in act: T.put(r, c)
        T.t += 1
    return T
def branch(T, r, lp, free, ours, net, ben, book, rng, br):
    """at a share of the doubtful calls: bid the same deal out for each likely call, so the calls are compared without any luck of the deal
    or of later calls. br: dict(P, T0, out, n)"""
    pr, cd = lp.exp().topk(O['brk'], 1); s = (free & (pr[:, 0] < .97) & (torch.rand(len(r), generator=rng) < O['br'])).nonzero()[:, 0]; k0 = br['n']; br['n'] += len(r)
    if not len(s): return
    pr = pr[s]; cd = cd[s]; ok = pr > .01; i, m = ok.nonzero(as_tuple=True); j = r[s][i]; b2 = copy.copy(book) if book else None
    U = take(T, b2, j); U.put(torch.arange(len(j)), cd[i, m]); U.t += 1; go(U, ours[j], net, ben, b2, rng, True, torch.zeros(len(j), dtype=torch.bool))
    q = impt(U.score(br['P'][j]) - br['T0'][j]) * torch.where(ours[j] == 0, 1., -1.); Q = torch.zeros(ok.shape); Q[i, m] = q; w = pr * ok; w = w / w.sum(1, keepdim=True); br['out'].append((k0 + s, cd, ok, pr, (Q - (w * Q).sum(1, keepdim=True)) * ok))
def take(T, book, j):
    """a new table made of rows j of T"""
    U = Table(T.H[j], T.vul[j]); U.t = T.t
    for a in ('A', 'top', 'who', 'dbl', 'ps', 'first', 'live', 'opener'): setattr(U, a, getattr(T, a)[j].clone())
    U.st = [[(h[j].clone(), c[j].clone()) for h, c in s] for s in T.st]
    if book: k = j.cpu().numpy(); book.X = [x[k] for x in book.X]; book.vul = book.vul[k]
    return U
def boards(n, rng): o = torch.rand(n, 52, generator=rng).argsort(1).argsort(1) // 13; return torch.stack([(o == i) for i in range(4)], 1).to(torch.int8), torch.randint(0, 2, (n, 2), generator=rng)
def fixed(a, b):
    """the numbered boards of match.py, turned so the dealer comes first"""
    from match import deal
    k = np.arange(a, b); own = np.stack([deal(i) for i in k]); H = np.stack([np.stack([own[j] == (i + p) % 4 for p in range(4)]) for j, i in enumerate(k)]).astype(np.int8); v = np.stack([k // 4 % 2, k // 8 % 2], 1); v = np.where((k % 2 == 1)[:, None], v[:, ::-1], v); return torch.from_numpy(H).to(DEV), torch.from_numpy(v.copy()).to(DEV), own
class Critic(nn.Module):
    """sees all four hands (training only)"""
    def __init__(s): super().__init__(); s.m = nn.Sequential(nn.Linear(208 + 193 + 8, 512), nn.GELU(), nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 1))
    def forward(s, x): return s.m(x)[:, 0]
@torch.inference_mode()
def test(net, ben, book, pair, E):
    H, v, B, P = E; n = len(H); g = torch.Generator(DEV).manual_seed(1); s = [run(H, v, torch.full((n,), i), net, ben, book, g, True).score(P) for i in (0, 1)]; d = impt(s[0] - s[1]); return d.mean().item(), d.std().item() / n ** .5
def options(a):
    for x in filter(None, a.split(',')): k, v = x.split('='); O[k] = type(O[k])(float(v)) if not isinstance(O[k], str) else v
def learn(net, opt, cr, oc, H, R, rec, g, br=None):
    """one PPO update of net on recorded calls; R (n,) reward of the side that made them"""
    n = len(H)
    # sequences: one per our player, (row, position)
    S = {}; seq = torch.full((n, 4, 16), -1); X, L, C, LP, FR, RW, VX = [], [], [], [], [], [], []; k = 0
    for t, r, x, l, c, lp, f in rec:
        seq[r, t % 4, min(t // 4, 15)] = torch.arange(k, k + len(r)); k += len(r); p = t % 4; o = torch.cat([H[r][:, (p + i) % 4] for i in range(4)], 1).float()
        X.append(x); L.append(l); C.append(c); LP.append(lp); FR.append(f); RW.append(R[r]); VX.append(torch.cat([o, x, Fn.one_hot(torch.full((len(r),), min(t // 4, 7)), 8).float()], 1))
    X, L, C, LP, FR, RW, VX = map(torch.cat, (X, L, C, LP, FR, RW, VX)); 
    with torch.no_grad(): V = cr(VX); adv = RW - V
    adv = (adv - adv[FR].mean()) / (adv[FR].std() + 1e-6); sq = seq.view(-1, 16); sq = sq[(sq >= 0).any(1)]; ln = int((sq >= 0).sum(1).max()); kl_ = en_ = 0.; nb = 0
    if br and br['out']:
        bi, bc, bm, bp, bq = map(torch.cat, zip(*br['out'])); bq = bq / ((bp * bq ** 2).sum() / bp.sum()).sqrt().clamp(min=.1); at = torch.full((len(X),), -1); at[bi] = torch.arange(len(bi))
    else: at = None
    for _ in range(O['ep']):
        for ix in torch.randperm(len(sq), generator=g).chunk(O['mb']):
            q = sq[ix]; st = zero(len(q)); loss = 0.; m = 0; idx = []; lps = []; ens = []; bl = []
            q = q[(q >= 0).sum(1).argsort(descending=True)]; alive = (q >= 0).sum(1)
            for u in range(ln):
                w = int((alive > u).sum())
                if not w: break
                st = [(h[:w], c[:w]) for h, c in st]; j = q[:w, u]; lo, st, _ = net(X[j], st); lp = torch.log_softmax(lo.masked_fill(~L[j], -1e9), 1); f = FR[j]; idx.append(j[f]); lps.append(lp[f].gather(1, C[j[f]][:, None])[:, 0]); ens.append(-(lp[f].exp() * lp[f].clamp(min=-30)).sum(1))
                if at is not None and (z := at[j] >= 0).any(): b = at[j[z]]; rb = (lp[z].gather(1, bc[b]).clamp(min=-30) - bp[b].clamp(min=1e-6).log()).clamp(max=3).exp(); bl.append((bp[b] * bm[b] * torch.minimum(rb * bq[b], rb.clamp(1 - O['clip'], 1 + O['clip']) * bq[b])).sum(1))
            j = torch.cat(idx); lp = torch.cat(lps); en = torch.cat(ens).mean(); ra = (lp - LP[j]).exp(); loss = -O['pg'] * torch.minimum(ra * adv[j], ra.clamp(1 - O['clip'], 1 + O['clip']) * adv[j]).mean() - O['ent'] * en - (torch.cat(bl).mean() if bl else 0.)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); kl_ += (LP[j] - lp).mean().item(); en_ += en.item(); nb += 1
    for _ in range(2):
        for j in torch.randperm(len(VX), generator=g).chunk(max(1, len(VX) // 2048)): l = Fn.mse_loss(cr(VX[j]), RW[j]); oc.zero_grad(); l.backward(); oc.step()
    return l.item() * 36, kl_ / nb, en_ / nb
def save(net, foe, out): f = lambda m: {k: v.half().cpu() for k, v in m.state_dict().items()}; torch.save(dict(net=f(net), foe=f(foe) if foe else None, opt=dict(O)), out)
def train(sec, out):
    torch.set_num_threads(O['thr']); torch.manual_seed(O['seed']); g = torch.Generator(DEV).manual_seed(O['seed']); ben = Bidder().requires_grad_(False); net = Bidder(); pair = Pair(); book = Book() if O['sys'] else None; cr = Critic()
    if O['init']: net.load_state_dict({k: v.float() for k, v in torch.load(O['init'], map_location=DEV)['net'].items()})
    if O['co']:
        foe = Bidder(); cf = Critic(); of = torch.optim.Adam(foe.parameters(), O['lr'], eps=1e-5); ocf = torch.optim.Adam(cf.parameters(), 1e-3)
        if O['opp']: foe.load_state_dict({k: v.float() for k, v in torch.load(O['opp'], map_location=DEV)['foe'].items()})
    opt = torch.optim.Adam(net.parameters(), O['lr'], eps=1e-5); oc = torch.optim.Adam(cr.parameters(), 1e-3); H, v, _ = fixed(20000, 22000); E = (H, v, None, tricks(pair, H)); t0 = time.time(); it = 0; ev = 0; bad = 0; print('start', test(net, ben, book, pair, E), flush=True); log = []
    while (el := time.time() - t0) < sec:
        fr = el / sec
        for q in opt.param_groups + (of.param_groups if O['co'] else []): q['lr'] = O['lr'] * min(1, it / 10 + .1) * (1 - .9 * fr)
        n = O['batch']; H, v = boards(n, g); ours = torch.randint(0, 2, (n,), generator=g); rec = []; rec2 = [] if O['co'] else None
        try:
            with torch.no_grad():
                P = tricks(pair, H); T0 = run(H, v, torch.full((n,), 2), net, ben, None, g).score(P); T = run(H, v, ours, net, foe if O['co'] else ben, book, g, mix=O['mix'], rec=rec, rec2=rec2, br=(br := dict(P=P, T0=T0, out=[], n=0) if O['br'] else None)); R = impt(T.score(P) - T0) * torch.where(ours == 0, 1., -1.) / 6
        except Exception as e:                                   # one odd auction may not end hours of learning
            bad += 1; print('skipped a batch:', type(e).__name__, flush=True)
            if bad > 20: raise
            continue
        a = learn(net, opt, cr, oc, H, R, rec, g, br)
        if O['co']: learn(foe, of, cf, ocf, H, -R, rec2, g)
        it += 1; log.append((R.mean().item() * 6, *a))
        if time.time() - ev > max(60, sec / 40):
            ev = time.time(); a = np.mean(log, 0); log = []; m, se = test(net, ben, book, pair, E); print(f'{el:6.0f}s it {it} boards {it * n} | sampled {a[0]:+.2f} critic mse {a[1]:.1f} kl {a[2]:.4f} ent {a[3]:.3f} | 2000 test boards {m:+.3f} ({se:.2f})' + (f' against the learning opponent {test(net, foe, book, pair, E)[0]:+.3f}' if O['co'] else ''), flush=True); save(net, foe if O['co'] else None, out)
    print('end', test(net, ben, book, pair, E)); save(net, foe if O['co'] else None, out)
@torch.inference_mode()
def play(path, a, b):
    """same output as match.play, for grading and comparing"""
    torch.set_num_threads(1); net = Bidder(); ben = Bidder(); z = torch.load(path, map_location=DEV); net.load_state_dict({k: v.float() for k, v in z['net'].items()}); O.update(sys=z['opt']['sys'], hon=z['opt'].get('hon', 0.), dfn=z['opt'].get('dfn', 0), full=z['opt'].get('full', 0), hc=z['opt'].get('hc', 0), slk=z['opt'].get('slk', 0.), ev=z['opt'].get('ev', 0), dst=z['opt'].get('dst', 0)); book = Book() if O['sys'] else None; H, v, own = fixed(a, b); g = torch.Generator(DEV).manual_seed(1); n = b - a; t0 = time.time(); k = np.arange(a, b); TT = []
    for side in (0, 1): TT.append(run(H, v, torch.from_numpy((side - k) % 2).to(DEV), net, ben, book, g, True))
    el = (time.time() - t0) / n / 2; out = []
    for j, i in enumerate(k):
        d = int(i % 4); T = []
        for side in (0, 1):
            q = TT[side]; c = [CALL[x] for x in q.A[j].tolist() if x]; tp = int(q.top[j]); con = None if tp < 0 else (BIDS[tp], int(q.dbl[j]), (int(q.first[j, q.who[j] % 2, tp % 5]) + d) % 4); st = [f'({x})' if (d + z - side) % 2 else x for z, x in enumerate(c)]
            while st and st[0] in ('P', '(P)'): st.pop(0)
            T.append(dict(calls=c, src='N' * len(c), notes=[''] * len(c), con=con, key='-'.join(x for x in st if x != '(P)') or 'open', t=el))
        out.append(dict(k=int(i), own=own[j].astype(np.uint8), dealer=d, vul=(int(i) // 4 % 2, int(i) // 8 % 2), T=T))
    return out
if __name__ == '__main__':
    if sys.argv[1] == 'train': options(sys.argv[4] if len(sys.argv) > 4 else ''); print(O); train(float(sys.argv[2]), sys.argv[3])
    else: from match import grade, report; B = play(sys.argv[2], int(sys.argv[3]), int(sys.argv[4])); B = grade(B); pickle.dump(B, open(sys.argv[5], 'wb')); report(B)
