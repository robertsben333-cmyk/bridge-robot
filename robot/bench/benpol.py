"""HandNets kaartkeuze bijstellen op wat Ben werkelijk speelt: python -m bench.benpol UIT.pt BESTAND.. (jsonl met BB/RB/BR; bieding erin of in basis/bod)
Alleen de laatste laag (768 -> 52) krijgt een kleine correctie met gewichtsstraf, gekozen met kruisvalidatie per spel."""
import glob, json, os, sys
import numpy as np, torch, torch.nn.functional as F
from robot.table import deal
from robot.player import Board, SEATS, CI, O, HN, load_handnet
torch.set_num_threads(int(os.environ.get('T', 2)))
def data(files, G):
    R = O._rdd_play(); X = []
    for f in files:
        for l in open(f):
            try: r = json.loads(l)
            except ValueError: continue
            i = r['i']; g = r if 'calls' in r else G.get(i)
            if 'fout' in r or not g or 'calls' not in g: continue
            B = Board(SEATS[i % 4], g['vul'], g['calls'], 'IMPs', 'ben'); h = deal(i); own = np.zeros(52, np.int8)
            for x in range(4): own[h[x]] = (x - B.di) % 4
            for k in ('BB', 'RB', 'BR'):
                if k not in r: continue
                pl = [CI[r[k][1][j:j + 2]] for j in range(0, 104, 2)]; from robot.player import CARDS
                se = R.history_seats([CARDS[c] for c in pl], R.LHO[B.dec], B.trump)[0]
                for p in range(48):
                    s = B.rel(se[p])
                    if k[0 if s % 2 == 0 else 1] != 'B': continue            # alleen kaarten die Ben koos
                    leg = own == s; leg[pl[:p]] = False
                    if p % 4:
                        led = pl[p // 4 * 4] // 13; y = leg & (np.arange(52) // 13 == led); leg = y if y.any() else leg
                    if leg.sum() < 2: continue
                    X.append((i, p, s, own, pl, B, leg, pl[p]))
    return X
def kenmerk(hn, X, bs=1024):
    H = []
    for a in range(0, len(X), bs):
        V = X[a:a + bs]; n = len(V); pl = np.full((n, 52), -1, np.int8)
        for j, x in enumerate(V): pl[j, :x[1]] = x[4][:x[1]]
        tok = np.empty((n, HN.ML), np.int32); m = np.zeros((n, 52), np.int8); cnt = np.zeros((n, 4), np.int64); HN.features(np.stack([x[3] for x in V]), pl, np.stack([x[5].auc for x in V]), np.stack([x[5].meta for x in V]), np.array([x[1] for x in V]), np.array([0 if x[2] == 2 else x[2] for x in V]), tok, m, cnt); L = int((tok != HN.NTOK - 1).sum(1).max()); T = np.concatenate([tok[:, :L], np.full((n, 1), HN.NTOK, np.int32)], 1)
        with torch.inference_mode(): H.append(hn.enc(torch.from_numpy(T)).float())
    return torch.cat(H).clone()
def leer(hn, H, leg, y, S, tr, wd, stap=300):
    """kleine correctie: gewicht (768,52), schaal; S: rol (leider/dummy/tegen) x situatie voor een klein-kaart-voorkeur"""
    W = torch.zeros(H.shape[1], 52, requires_grad=True); K = torch.zeros(S.shape[1], 13, requires_grad=True); a = torch.zeros(1, requires_grad=True); opt = torch.optim.Adam([W, K, a], 3e-3); base = hn.pol(H).detach(); idx = torch.from_numpy(np.where(tr)[0]); g = torch.Generator().manual_seed(0)
    f = lambda j: base[j] * torch.exp(a) + H[j] @ W + (S[j] @ K).repeat(1, 4)
    for t in range(stap):
        j = idx[torch.randint(len(idx), (2048,), generator=g)]; l = F.cross_entropy(f(j).masked_fill(~leg[j], -1e4), y[j]) + wd * (W ** 2).sum() + .1 * wd * (K ** 2).sum(); opt.zero_grad(); l.backward(); opt.step()
    return W.detach(), K.detach(), a.detach(), f
def main(uit, files):
    G = {}
    for f in glob.glob('bench/uit/basis.w*.jsonl') + glob.glob('bench/uit/bod.w*.jsonl'):
        for l in open(f): r = json.loads(l); G[r['i']] = r
    hn = load_handnet(os.path.join('robot', 'handnet.pt')); hn.requires_grad_(False); X = data(files, G); H = kenmerk(hn, X); leg = torch.from_numpy(np.stack([x[6] for x in X])); y = torch.tensor([x[7] for x in X]); I = np.array([x[0] for x in X]); P = np.array([x[1] for x in X]); s = np.array([x[2] for x in X]); vol = np.array([x[1] % 4 > 0 and x[7] // 13 == x[4][x[1] // 4 * 4] // 13 for x in X])
    kl = np.where(P == 0, 0, np.where(P % 4 == 0, 1, np.where(vol, 2, 3))) + 4 * np.where(s == 0, 0, np.where(s == 2, 1, 2)); S = F.one_hot(torch.from_numpy(kl), 12).float(); lp0 = F.log_softmax(hn.pol(H).masked_fill(~leg, -1e4), 1)[torch.arange(len(y)), y].numpy(); print(len(X), 'keuzes van Ben op', len(set(I)), 'spellen; HandNet', lp0.mean().round(4)); best = None
    for wd in (3e-4, 1e-3, 3e-3, 1e-2, 1.):
        out = np.zeros(len(X))
        for v in range(4):
            te = I % 4 == v; *_, f = leer(hn, H, leg, y, S, ~te, wd); j = torch.from_numpy(np.where(te)[0])
            with torch.no_grad(): out[te] = F.log_softmax(f(j).masked_fill(~leg[j], -1e4), 1)[torch.arange(len(j)), y[j]].numpy()
        d = np.array([(out - lp0)[I == i].mean() for i in set(I)]); print(f'wd {wd}: {out.mean():.4f}  winst {(out - lp0).mean():+.4f} (se {d.std() / len(d) ** .5:.4f})', {n: round(float((out - lp0)[k].mean()), 3) for n, k in (('leider', s % 2 == 0), ('tegen', s % 2 == 1), ('klein', np.array([x[7] % 13 >= 5 for x in X])))})
        if best is None or out.mean() > best[0]: best = (out.mean(), wd)
    W, K, a, _ = leer(hn, H, leg, y, S, np.ones(len(X), bool), best[1]); torch.save(dict(W=W, K=K, a=a, wd=best[1], n=len(X)), uit)
if __name__ == '__main__': main(sys.argv[1], sys.argv[2:])
