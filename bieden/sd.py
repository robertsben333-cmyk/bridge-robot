"""Expected score of contracts, single dummy (model of the public Single Dummy Solver), plus double dummy."""
import os, sys, importlib, numpy as np
sys.path.insert(0, os.environ.get('SDS', '/home/claude/robertsben333-cmyk/single-dummy-solver'))
from engine import score
from ddgen import hands_str
_m = [None]
def evaluate(items):
    """items: (own (52,), level, strain, declarer 0-3, dbl, (vulNS, vulEW)) -> list of (single dummy, double dummy) score for NS"""
    E = importlib.import_module('rdd.engine')
    if _m[0] is None: _m[0] = E.Engine().model('cons')
    V = {(0, 0): 'o', (1, 0): 'n', (0, 1): 'e', (1, 1): 'b'}
    df = E.make_rows([dict(hands=hands_str(o), level=l, strain=s, dbl=x, declarer='NESW'[d], vul=V[tuple(int(a) for a in v)], scoring='I', auction=None, dealer='N') for o, l, s, d, x, v in items]); P = _m[0].run(df)[0]; out = []
    for (o, l, s, d, x, v), p, dd in zip(items, P, df['dd'].values):
        w = int(v[d % 2]); z = [score(l, s, int(np.clip(dd + k, 0, 13)), w, x) for k in range(-3, 4)]; g = 1 if d % 2 == 0 else -1; out.append((g * float(p @ z), g * score(l, s, int(dd), w, x)))
    return out
