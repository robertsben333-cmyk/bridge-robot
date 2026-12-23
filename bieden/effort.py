"""Which calls deserve thinking time? python effort.py make A B out.pkl: bids boards and, at every call the net makes for us, measures what
simulation gains with 32, 96, 256 or 768 layouts, judged on 768 other layouts. python effort.py fit files*.pkl: a gradient model on that."""
import sys, pickle, time, numpy as np
from engine import *; import engine, match
NS = (32, 96, 256, 768); DATA = []
def feats(s, seat, hand, p):
    q = sorted(p.values(), reverse=True) + [0, 0, 0]; k = sorted(p, key=lambda c: -p[c])[:3]; i, b = s.last(); v = np.array(list(p.values())); lv = lambda c: int(c[0]) if c[0] in '1234567' else 0; f = F(hand[None]); mine = b is not None and s.who(i) % 2 == seat % 2
    return dict(p1=q[0], p2=q[1], p3=q[2], ent=float(-(v * np.log(v + 1e-9)).sum()), pas=p.get('P', 0), dbl=p.get('X', 0), top=lv(k[0]), second=lv(k[1]) if len(k) > 1 else 0, best_pass=k[0] == 'P', second_pass=len(k) > 1 and k[1] == 'P', second_dbl=len(k) > 1 and k[1] == 'X', level=lv(b) if b else 0, mine=mine, none=b is None, dstate=s.dbl(), ends=len(s.c) >= 3 and s.c[-2:] == ['P', 'P'],
        slam=sum(p[c] for c in p if lv(c) >= 6), game=sum(p[c] for c in p if c in ('3N', '4H', '4S', '5C', '5D')), vu=s.vul[seat % 2], vt=s.vul[1 - seat % 2], hcp=int(f.p[0]), long=int(f.sh[0, 0]), short=int(f.sh[0, 3]), calls=len(s.c), bids=sum(c != 'P' for c in s.c), ours=sum(c != 'P' for i, c in enumerate(s.c) if s.who(i) % 2 == seat % 2), theirs=sum(c != 'P' for i, c in enumerate(s.c) if s.who(i) % 2 != seat % 2), passed=len(s.c) >= 4 and s.c[(seat - s.d) % 4] == 'P')
def rule(W, lp):
    u = W.mean(0) - OPT['jse'] * W.std(0) / len(W) ** .5 + OPT['jp'] * lp; return int(np.argmax(u)), u
class Study(Auction):
    def judge(s, seat, hand, p, rng):
        c = sorted(p, key=lambda k: -p[k])[:4]; c = [k for k in c if p[k] > .01]; ft = feats(s, seat, hand, p)
        if len(c) < 2: DATA.append((ft, None)); return c[0], ''
        n = NS[-1]; OPT.update(K=1500, out=2 * n); D = s.deal(seat, hand, rng=rng); OPT.update(K=300, out=128); j = rng.permutation(2 * n); t0 = time.time(); V = s.rollout({d: D[d][j] for d in range(4)}, seat, c); dt = time.time() - t0; W = imp(np.round(V - V[:, [0]])).astype(float); lp = np.log([p[k] / p[c[0]] for k in c]); T = W[n:].mean(0); pick = []; cheap = None
        for m in NS:
            k, u = rule(W[:m], lp); pick.append(k)
            if m == 96: g = np.sort(u)[::-1]; cheap = dict(gap=float(g[0] - g[1]), sd=float(W[:m].std(0).max()), same=float((W[:m] == 0).all(1).mean()), top_u=float(g[0]), k96=k, k32=pick[0])
        DATA.append((ft, dict(gain=[float(T[k]) for k in pick], cheap=cheap, best=float(T.max()), calls=c, cand=[float(x) for x in T], s=dt, key=s.key(seat % 2)))); return c[pick[-1]], ''
def make(a, b, out):
    N = match.nodes('jsure=0.9999,jp=0.2')
    for k in range(a, b):
        own = match.deal(k); h = [(own == i).astype(np.int8) for i in range(4)]; v = (k // 4 % 2, k // 8 % 2)
        for side in (0, 1): z = len(DATA); Study(k % 4, v, side, N).bid(h, np.random.default_rng([k, side])); DATA[z:] = [(dict(f, k=k), g) for f, g in DATA[z:]]
        pickle.dump(DATA, open(out, 'wb'))
def fit(files):
    from sklearn.ensemble import HistGradientBoostingRegressor as G
    A = sum((pickle.load(open(f, 'rb')) for f in files), []); nb = len({f['k'] for f, _ in A}); print(nb, 'boards,', len(A), 'net calls,', sum(g is not None for _, g in A), 'with an alternative'); A = [(f, g) for f, g in A if g]
    Y = np.array([g['gain'] for _, g in A]); print('IMP a board (both seats of the match) if always simulating with', dict(zip(NS, (Y.sum(0) / nb).round(3))), 'perfect', round(sum(g['best'] for _, g in A) / nb, 3)); names = [k for k in A[0][0] if k != 'k']; X = np.array([[float(f[n]) for n in names] for f, _ in A]); cn = list(A[0][1]['cheap']); C = np.array([[float(g['cheap'][n]) for n in cn] for _, g in A]); kk = np.array([f['k'] for f, _ in A]); fo = kk % 5
    def cv(X, y):
        o = np.zeros(len(y))
        for i in range(5): o[fo == i] = G(max_iter=150, learning_rate=.04, max_leaf_nodes=8, min_samples_leaf=60, l2_regularization=5).fit(X[fo != i], y[fo != i]).predict(X[fo == i])
        return o
    for nm, X_, y, base in (('think at all (96 layouts, against the net alone)', X, Y[:, 1], X[:, 0] < .9), ('768 instead of 96 layouts', np.column_stack([X, C]), Y[:, 3] - Y[:, 1], None)):
        o = cv(X_, y); q = np.argsort(-o); print(nm + ': total', round(y.sum() / nb, 3), 'IMP a board'); 
        for fr in (.05, .1, .2, .3, .5, .75): m = q[:int(fr * len(q))]; print(f'   top {fr:.0%} by the model: {y[m].sum() / nb:+.3f}   at random: {fr * y.sum() / nb:+.3f}')
        if base is not None: print(f'   today (net less than 90% sure, {base.mean():.0%} of calls): {y[base].sum() / nb:+.3f}')
if __name__ == '__main__': make(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]) if sys.argv[1] == 'make' else fit(sys.argv[2:])
