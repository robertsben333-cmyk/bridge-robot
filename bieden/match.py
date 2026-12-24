"""python match.py play A B out.pkl [options]   boards A..B, both tables;  match.py score out*.pkl;  match.py compare a*.pkl -- b*.pkl"""
import sys, time, pickle, numpy as np, torch
from engine import Auction, Oracle, imp, shared, OPT
def deal(k): r = np.random.default_rng([k, 77]); o = np.argsort(np.argsort(r.random(52))) // 13; return o.astype(np.uint8)
def play(a, b, nodes):
    torch.set_num_threads(1); out = []
    for k in range(a, b):
        own = deal(k); h = [(own == i).astype(np.int8) for i in range(4)]; v = (k // 4 % 2, k // 8 % 2); T = []
        for side in (0, 1):
            t = time.time(); A = (Oracle if OPT.get('oracle') else Auction)(k % 4, v, side, nodes); A.true = h; Oracle.level = {1: 'pair', 2: 'all'}.get(OPT.get('oracle')); A.bid(h, np.random.default_rng([k, side])); T.append(dict(calls=A.c, src=''.join(l['src'] for l in A.log), notes=[l['note'] for l in A.log], con=A.contract(), key=A.key(side), t=time.time() - t))
        out.append(dict(k=k, own=own, dealer=k % 4, vul=v, T=T))
    return out
def grade(B):
    import sd
    it = []; ref = []
    for i, b in enumerate(B):
        for j, t in enumerate(b['T']):
            t['sd'] = t['dd'] = 0.
            if t['con'] and 'done' not in t: (c, x, d) = t['con']; it.append((b['own'], int(c[0]), c[1], d, x, b['vul'])); ref.append((i, j))
    for z in range(0, len(it), 400):
        for (i, j), (s, d) in zip(ref[z:z + 400], sd.evaluate(it[z:z + 400])): B[i]['T'][j].update(sd=s, dd=d)
    for b in B:
        for m in ('sd', 'dd'): b[m] = float(imp(round(b['T'][0][m] - b['T'][1][m]))) if b['T'][0]['con'] != b['T'][1]['con'] else 0.
    return B
def report(B):
    s = np.array([b['sd'] for b in B]); d = np.array([b['dd'] for b in B]); n = len(s); print(f'{n} boards  single dummy {s.mean():+.2f} (se {s.std()/n**.5:.2f})  double dummy {d.mean():+.2f} (se {d.std()/n**.5:.2f})  same contract {np.mean([b["T"][0]["con"]==b["T"][1]["con"] for b in B]):.0%}  bidding s/board {np.mean([t["t"] for b in B for t in b["T"]]):.2f}')
def nodes(opt):
    """opt: 'comp=1,extra=0,...'"""
    import system
    for x in filter(None, opt.split(',')): k, v = x.split('='); OPT[k] = float(v) if '.' in v else int(v)
    if OPT['comp']: import compete; compete.on()
    return system.NODE
def compare(A, B):
    a, b = ({x['k']: x['sd'] for x in Z} for Z in (A, B)); d = np.array([b[k] - a[k] for k in a if k in b]); print(f'second minus first: {d.mean():+.3f} (se {d.std() / len(d) ** .5:.3f}), {(d != 0).sum()} of {len(d)} boards differ')
if __name__ == '__main__':
    L = lambda fs: sum((pickle.load(open(f, 'rb')) for f in fs), [])
    if sys.argv[1] == 'play': pickle.dump(grade(play(int(sys.argv[2]), int(sys.argv[3]), nodes(sys.argv[5] if len(sys.argv) > 5 else ''))), open(sys.argv[4], 'wb'))
    elif sys.argv[1] == 'compare': i = sys.argv.index('--'); compare(L(sys.argv[2:i]), L(sys.argv[i + 1:]))
    else: report(L(sys.argv[2:]))
