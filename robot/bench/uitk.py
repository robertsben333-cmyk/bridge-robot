"""Twee varianten van de uitkomst in echte partijen tegen Ben als leider: python -m bench.uitk VARIANT_A VARIANT_B A B MAP [K] [SA]
Per spel de uitkomst van beide varianten uit dezelfde verdelingen; alleen als die verschilt worden beide uitgespeeld (de rest van
het tegenspel door variant A). Gelijke uitkomsten tellen als nul. python -m bench.uitk tel MAP VARIANT_B"""
import glob, json, os, sys, time, traceback
import numpy as np
from bench.speel import bieding, lees
def werk(a, b, A, E, m, k, K, sa, P, Q):
    from robot.table import Table, load_ben, deal, VULS, VB, CARDS, SEATS, Board, ben_env; import torch; torch.set_num_threads(1); ben_env.thread_env(True)
    T = Table(load_ben('ref', os.path.join(m, 'ben_conf')), P); G = bieding(m); klaar = set(lees(m, 'uk_' + b)); n = 0
    for i in range(A + k, E, K):
        g = G.get(i)
        if i in klaar or not g or 'calls' not in g or all(c in ('PASS', 'X', 'XX') for c in g['calls']): continue
        h, dl, vul = deal(i), i % 4, VULS[VB[i % 16]]; B = Board(SEATS[dl], vul, g['calls'], 'IMPs', 'ben')
        if sa and B.strain != 'N': continue
        r = dict(i=i, sa=B.strain == 'N'); T.sleutel = (i, 1); T.log = []
        try:
            c = []
            for R in (P, Q): T.robot = R; T.schoon(); c.append(T.beslis(Board(SEATS[dl], vul, g['calls'], 'IMPs', 'ben'), h, []))
            T.robot = P; r['kaart'] = c
            if c[0] != c[1]:
                r['n'] = []
                for x in c: T.schoon(); t, y, _ = T.play(h, dl, vul, g['calls'], 'ben', 'robot', na=(Board(SEATS[dl], vul, g['calls'], 'IMPs', 'ben'), [x])); r['n'].append(t); n += 1
                r['imp'] = int(np.sign(B.pts[r['n'][0]] - B.pts[r['n'][1]]) * abs(__import__('robot.player', fromlist=['imps']).imps(B.pts[r['n'][0]] - B.pts[r['n'][1]])))
        except Exception as e: r['fout'] = repr(e)[:300]; r['tb'] = traceback.format_exc()[-800:]
        with open(os.path.join(m, f'uk_{b}.w{k}.jsonl'), 'a') as o: o.write(json.dumps(r) + '\n')
        ben_env.trim_heap()
        if n >= 14: return 3
    return 0
def tel(m, b):
    R = lees(m, 'uk_' + b); X = [r for r in R.values() if 'imp' in r]; y = np.array([r['imp'] for r in X], float); s = np.array([r['n'][0] - r['n'][1] for r in X], float); N = sum('fout' not in r for r in R.values())
    print(f"{b}: {N} spellen, {sum('fout' in r for r in R.values())} fouten, {len(X)} andere uitkomsten"); 
    if len(y) > 1: print(f'  per andere uitkomst {y.mean():+.2f} IMP (se {y.std(ddof=1) / len(y) ** .5:.2f}), {s.mean():+.2f} slag (se {s.std(ddof=1) / len(y) ** .5:.2f}); per spel {y.sum() / N:+.3f} IMP')
if __name__ == '__main__':
    x = sys.argv[1:]
    if x[0] == 'tel': tel(*x[1:]); sys.exit()
    a, b, A, E, m = x[0], x[1], int(x[2]), int(x[3]), os.path.abspath(x[4]); K = int(x[5]) if len(x) > 5 else 7; sa = len(x) > 6; os.environ['OMP_NUM_THREADS'] = '1'; os.environ['RDD_MSOLVER_THREADS'] = '1'
    import copy, gc, torch; torch.set_num_threads(1); torch.set_num_interop_threads(1); from bench import varianten; P = varianten.speler(a); Q = varianten.speler(b); varianten.warm(P); varianten.warm(Q); gc.collect(); gc.freeze(); W = {k: None for k in range(K)}; bad = {}
    while W:
        for k in list(W):
            if W[k] is not None:
                pid, st = os.waitpid(W[k], os.WNOHANG)
                if not pid: continue
                rc = os.waitstatus_to_exitcode(st)
                if rc != 3: bad[k] = bad.get(k, 0) + 1
                if rc == 0 or bad.get(k, 0) > 4: del W[k]; continue
            pid = os.fork()
            if not pid:
                rc = 1; f = os.open(os.path.join(m, f'uk.w{k}.log'), os.O_CREAT | os.O_WRONLY | os.O_APPEND); os.dup2(f, 1); os.dup2(f, 2)
                try: from rdd import msolver; msolver._pool = None; rc = werk(a, b, A, E, m, k, K, sa, P, Q)
                except BaseException: traceback.print_exc()
                finally: sys.stdout.flush(); os._exit(rc)
            W[k] = pid
        time.sleep(1)
    tel(m, b)
