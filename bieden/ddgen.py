"""Random deals with double dummy tables. python ddgen.py N seed out.npz  -> own uint8 (n,52) seat per card, card order S,H,D,C A..2; dd uint8 (n,4,5) seat NESW, strain SHDCN"""
import sys, time, os, numpy as np
sys.path.insert(0, os.environ.get('SDS', '/home/claude/robertsben333-cmyk/single-dummy-solver'))
from rdd import msolver
R = 'AKQJT98765432'
def hands_str(o): return {s: '.'.join(''.join(R[c] for c in range(13) if o[13 * k + c] == i) for k in range(4)) for i, s in enumerate('NESW')}
def rand(n, rng): return (np.argsort(np.argsort(rng.random((n, 52)), 1), 1) // 13).astype(np.uint8)
def tables(own):
    T = msolver.tables([hands_str(o) for o in own]); return np.array([[[t[st][s] for st in 'SHDCN'] for s in 'NESW'] for t in T], np.uint8)
if __name__ == '__main__':
    n, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; own = rand(n, np.random.default_rng(seed)); t = time.time(); dd = tables(own)
    np.savez_compressed(out, own=own, dd=dd); print(n, 'deals', round(time.time() - t, 1), 's', dd.mean((0, 1)))
