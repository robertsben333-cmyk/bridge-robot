"""Hoeveel beter kent een speler de verborgen handen? Winst in nats op de echte verdeling, zonder double dummy.

  python -m bench.leesmaat BRON MAP [K] [N]     BRON 'ben' (echte Ben-partijen) of 'sein' (zelfspel van HandNet waarin de
                                            tegenspelers bij gelijke kaarten de afspraak volgen)
Per lezing: gemiddelde log-kans op de echte handen min die van HandNet zelf. De normering komt uit 256 trekkingen."""
import glob, json, os, subprocess, sys
import numpy as np
from bench.speel import lees, HIER
BAYES = [(m, v, t) for m, v, t in ((1, .02, 1.), (4, .02, 1.), (4, .1, 1.), (12, .02, 1.))]
LEES = {'bayes': {}, 'net': {}, 'seinbayes': {}, 'ben': {'ben': dict(wij='ben', zij='ben'), 'zij': dict(wij='mens', zij='ben')}, 'sein': {'xavier': dict(wij='xavier', zij='xavier'), 'geen': dict(wij='geen', zij='geen')}}
def zelfspel(P, B, h, rng):
    """HandNet speelt alle stoelen; een tegenspeler die een kleintje kiest, kiest de afgesproken kaart uit zijn kleintjes in die kleur"""
    from robot.player import SEATS, CARDS, CI
    H = {SEATS[x]: [CARDS[c] for c in h[x]] for x in range(4)}; du = P.R.PARTNER[B.dec]; pl = []
    for p in range(44):
        mv = P.R.history_seats(pl, P.R.LHO[B.dec], B.trump)[2] if p else P.R.LHO[B.dec]; v = B.dec if mv == du else mv; hh = {v: H[v]} if p == 0 else {v: H[v], du: H[du]}
        left = [c for c in H[mv] if c not in pl]
        if p % 4: left = [c for c in left if c[0] == pl[p // 4 * 4][0]] or left
        lg = P.hn.pol(P.look(B, hh, pl, v)[0].clone())[0, [CI[c] for c in left]].float().detach().numpy(); q = np.exp(lg - lg.max()); c = left[rng.choice(len(left), p=q / q.sum())]
        if mv not in (B.dec, du) and CI[c] % 13 >= 5:
            ks = [CI[x] for x in left if x[0] == c[0] and CI[x] % 13 >= 5]; dum = [CI[x] for x in H[du] if x not in pl] if p else []
            c = CARDS[P.AF.kies(B, SEATS.index(mv), [CI[x] for x in H[mv] if x not in pl], dum, [CI[x] for x in pl], ks)[0]]
        pl.append(c)
    return pl
def werk(bron, map_, k, K, N, M=256):
    import torch; torch.set_num_threads(1)
    from robot.player import Player, Board, SEATS, CARDS, CI, HN; from robot.table import deal
    torch.set_grad_enabled(False); from robot.player import OUD; P = Player(**OUD); P.hn.requires_grad_(False); G = lees(map_, 'basis'); f = open(os.path.join(map_, f'lees_{bron}.w{k}.jsonl'), 'w'); g_ = torch.Generator().manual_seed(k)
    for i in sorted(G)[k::K][:max(1, N // K)]:
        g = G[i]
        if 'BB' not in g: continue
        h = deal(i); B = Board(SEATS[i % 4], g['vul'], g['calls'], 'IMPs', 'ben'); H = {SEATS[x]: [CARDS[c] for c in h[x]] for x in range(4)}; du = P.R.PARTNER[B.dec]; s = g['BB'][1]
        pl = [s[j:j + 2] for j in range(0, 104, 2)] if bron in ('ben', 'bayes', 'net') else zelfspel(P, B, h, np.random.default_rng(i)); echt = np.zeros((1, 52), np.int8)
        for x in range(4): echt[0, h[x]] = (x - B.di) % 4
        for p in (4, 8, 12, 16, 20, 24, 28):
            hist = pl[:p]; pc = [CI[c] for c in hist]; ps = [SEATS.index(x) for x in P.R.history_seats(hist, P.R.LHO[B.dec], B.trump)[0]]
            for v in range(4):
                if v == (B.di + 2) % 4: continue
                V = SEATS[v]; hx, m, cnt, kn = P.look(B, {V: H[V], du: H[du]}, hist, V); new, _ = HN.sample(P.hn, hx, m, cnt, M, g_)
                for c, r in kn.items(): new[:, c] = r
                r = dict(i=i, p=p, rol='leider' if v == B.di else 'tegen', lp=float(P.logp(hx, m, cnt, echt)[0]), nt=B.strain == 'N')
                if bron == 'net':                                     # Bens eigen speelnetten als leesmodel (kben 0: HandNet, 1: alleen tegenstanders, 2: iedereen)
                    from robot.weger import Weger
                    if not hasattr(P, 'wn'): P.wn = {'1': Weger(P, 12, .002, kben=1), '1 rij': Weger(P, 12, .002, kben=1, rij=1)}
                    rz = [x for x in (0, 1, 3) if x != (v - B.di) % 4]; b0, b1 = P.wn['1'].bod(B, new, rz) - P.logp(hx, m, cnt, new), P.wn['1'].bod(B, echt, rz)[0] - P.logp(hx, m, cnt, echt)[0]
                    def zet(naam, a, e): z = np.exp(a - a.max()); r[naam] = float(e - (np.log(z.mean()) + a.max())); r[naam + '_ess'] = float(z.sum() ** 2 / (z * z).sum() / M)
                    for b, W in P.wn.items():
                        x, y = W.kaart(B, new, pc, ps, rz), W.kaart(B, echt, pc, ps, rz)[0]
                        for kt in (.75, 1.): zet(f'kben {b} kt {kt}', b0 + kt * x, b1 + kt * y)
                if bron == 'seinbayes':                               # Bayes met en zonder de afspraken, als de tegenspelers ze echt spelen
                    from robot.weger import Weger
                    if not hasattr(P, 'w1'): P.w1 = Weger(P, 12, .002); P.lz2 = {fl: P.AF.Lezer(P, fl) for fl in (.02, .05, .1, .2)}
                    rz = [x for x in (0, 1, 3) if x != (v - B.di) % 4]; g1 = lambda o: P.w1.bod(B, o, rz) + .75 * P.w1.kaart(B, o, pc, ps, rz) - P.logp(hx, m, cnt, o)
                    a0, e0 = g1(new), g1(echt)[0]
                    def zet(naam, a, e): z = np.exp(a - a.max()); r[naam] = float(e - (np.log(z.mean()) + a.max())); r[naam + '_ess'] = float(z.sum() ** 2 / (z * z).sum() / M)
                    zet('zonder', a0, e0); P.sig = dict(wij='xavier', zij='xavier'); w = P.wie(B, V); P.sig = None
                    for fl, lz in P.lz2.items():
                        ca, ce = lz.corr(B, new, pc, ps, w), lz.corr(B, echt, pc, ps, w)[0]
                        zet(f'afspr {fl}', a0 + ca, e0 + ce)
                        if fl == .1: zet('afspr .1*.7', a0 + .7 * ca, e0 + .7 * ce)
                if bron == 'bayes':
                    from robot.weger import Weger
                    if not hasattr(P, 'wg'): P.wg = {}
                    rz = [x for x in (0, 1, 3) if x != (v - B.di) % 4]; q0 = P.logp(hx, m, cnt, new), P.logp(hx, m, cnt, echt)
                    K0 = {t: (lambda W: (W.kaart(B, new, pc, ps, rz), W.kaart(B, echt, pc, ps, rz)[0]))(P.wg.setdefault(('t', t), Weger(P, temp=t))) for t in (1., 1.5)}
                    bs = {}
                    for vl in (.02, .005, .001): W_ = P.wg.setdefault(vl, Weger(P, 12, vl)); bs[vl] = W_.bod(B, new, rz), W_.bod(B, echt, rz)[0]
                    P.sig = dict(wij='ben', zij='ben'); w = P.wie(B, V); cb = P.lz.corr(B, new, pc, ps, w), P.lz.corr(B, echt, pc, ps, w)[0]; P.sig = None
                    def zet(naam, a, e): z = np.exp(a - a.max()); r[naam] = float(e - (np.log(z.mean()) + a.max())); r[naam + '_ess'] = float(z.sum() ** 2 / (z * z).sum() / M)
                    fw = lambda vl, t, kt, c=0.: (bs[vl][0] + kt * K0[t][0] + c * cb[0] - q0[0], bs[vl][1] + kt * K0[t][1] + c * cb[1] - q0[1][0])
                    for vl in bs: zet(f'vloer {vl}', *fw(vl, 1., .75))
                    for kt in (0., .25, .5, 1.): zet(f'kt {kt}', *fw(.005, 1., kt))
                    zet('temp 1.5', *fw(.005, 1.5, 1.)); zet('benkl .5', *fw(.005, 1., .5, .5)); zet('benkl 1', *fw(.005, 1., .75, 1.))
                for naam, sig in LEES[bron].items():
                    P.sig = sig; w = P.wie(B, V); a = P.lz.corr(B, new, pc, ps, w); e = P.lz.corr(B, echt, pc, ps, w)[0]; z = np.exp(a - a.max()); r[naam] = float(e - (np.log(z.mean()) + a.max())); r[naam + '_ess'] = float(z.sum() ** 2 / (z * z).sum() / M)
                P.sig = None; f.write(json.dumps(r) + '\n')
        f.flush()
def tel(bron, map_):
    R = [json.loads(l) for q in glob.glob(os.path.join(map_, f'lees_{bron}.w*.jsonl')) for l in open(q)]
    for naam in LEES[bron] or [k for k in R[0] if k + '_ess' in R[0]]:
        for rol in ('leider', 'tegen'):
            u = [r for r in R if r['rol'] == rol]; I = sorted({r['i'] for r in u}); x = [np.mean([r[naam] for r in u if r['i'] == i]) for i in I]
            print(f'{bron} {naam:12s} {rol:7s} {len(I)} spellen  winst {np.mean(x):+.3f} nats (se {np.std(x) / len(x) ** .5:.3f})  basis {np.mean([r["lp"] for r in u]):.2f}  ess {np.mean([r[naam + "_ess"] for r in u]):.2f} | per ply', {p: round(float(np.mean([r[naam] for r in u if r['p'] == p])), 2) for p in (4, 8, 12, 16, 20, 24, 28)})
if __name__ == '__main__':
    x = sys.argv[1:]
    if x[0] == '_w': os.environ['OMP_NUM_THREADS'] = '1'; werk(x[1], x[2], int(x[3]), int(x[4]), int(x[5]))
    elif x[0] == 'tel': tel(x[1], x[2])
    else:
        m = os.path.abspath(x[1]); K = int(x[2]) if len(x) > 2 else 6; N = int(x[3]) if len(x) > 3 else 150
        print([q.wait() for q in [subprocess.Popen([sys.executable, '-m', 'bench.leesmaat', '_w', x[0], m, str(k), str(K), str(N)], cwd=HIER) for k in range(K)]]); tel(x[0], m)
