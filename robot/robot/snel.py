"""Snelle versie (numba) van twee schatters in motor/rdd: consfeat103._expect en bidfreq._expect_w. Zelfde verwachting, andere
trekkingen (kaarten delen met een gedeeltelijke Fisher-Yates in plaats van sorteren), dus gelijk op steekproefruis na."""
import numpy as np
from numba import njit
@njit(cache=True, fastmath=True)
def _deel(su, pt, ct, k, lo, hi, hb, fac, hf, tries, target, most, seed):
    """som gewicht, som gewicht^2 en gewogen sommen (k,9): lengtes, punten, punten per kleur"""
    np.random.seed(seed); m = len(su); A = np.zeros((k, 9)); sw = 0.0; s2 = 0.0; ix = np.arange(m); L = np.zeros((k, 4), np.int64); Q = np.zeros((k, 4), np.int64); C = np.zeros(k, np.int64); n = 0
    ts = np.zeros(4, np.int64); tq = np.zeros(4, np.int64); tc = 0
    for i in range(m): ts[su[i]] += 1; tq[su[i]] += pt[i]; tc += ct[i]
    for r in range(most):
        for t in range(tries):
            n += 1; w = 1.0; ok = True
            for s in range(4): L[k - 1, s] = ts[s]; Q[k - 1, s] = tq[s]
            C[k - 1] = tc; e = m
            for j in range(k):
                if j < k - 1:
                    for s in range(4): L[j, s] = 0; Q[j, s] = 0
                    C[j] = 0
                    for x in range(13):
                        z = int(np.random.random() * e); e -= 1; c = ix[z]; ix[z] = ix[e]; ix[e] = c; s = su[c]; L[j, s] += 1; Q[j, s] += pt[c]; C[j] += ct[c]
                    for s in range(4): L[k - 1, s] -= L[j, s]; Q[k - 1, s] -= Q[j, s]
                    C[k - 1] -= C[j]
                P = Q[j, 0] + Q[j, 1] + Q[j, 2] + Q[j, 3]
                if hb[j]:
                    a = L[j, 0]; b = a
                    ok = lo[j, 0] <= P <= hi[j, 0] and lo[j, 9] <= C[j] <= hi[j, 9]
                    for s in range(4):
                        v = L[j, s]; a = max(a, v); b = min(b, v); ok = ok and lo[j, 1 + s] <= v <= hi[j, 1 + s] and lo[j, 5 + s] <= min(Q[j, s], 10) <= hi[j, 5 + s]
                    ok = ok and lo[j, 10] <= a <= hi[j, 10] and lo[j, 11] <= min(b, 3) <= hi[j, 11]
                    if not ok: break
                if hf[j]: w *= fac[j, P] * fac[j, 38 + L[j, 0] * 14 + L[j, 1]] * fac[j, 234 + L[j, 2]] * fac[j, 248 + L[j, 3]] + .01
            if not ok: continue
            sw += w; s2 += w * w
            for j in range(k):
                for s in range(4): A[j, s] += w * L[j, s]; A[j, 5 + s] += w * Q[j, s]; A[j, 4] += w * Q[j, s]
        if s2 > 0 and sw * sw / s2 >= target: break
    return sw, s2, A, n
def _vak(boxes, k):
    lo = np.zeros((k, 12), np.int64); hi = np.zeros((k, 12), np.int64); hb = np.zeros(k, np.bool_)
    for j, b in enumerate(boxes):
        if b is not None: lo[j], hi[j], hb[j] = b[0], b[1], True
    return lo, hi, hb
def zet(CF, BF):
    """vervang de schatters; CF: consfeat103 zoals de motor hem gebruikt"""
    su, pt, ct = (np.asarray(x, np.int64) for x in (CF.SUIT52, CF.PTS52, CF.CTL52)); nul = np.zeros((3, 262))
    def expect(rng, unk, k, boxes, tries):
        m = len(unk); ns = np.bincount(su[unk], minlength=4); ps = np.bincount(su[unk], weights=pt[unk], minlength=4)
        flat = (np.tile(ns / k, (k, 1)).astype(float), np.full(k, ps.sum() / k), np.tile(ps / k, (k, 1)).astype(float))
        if all(b is None for b in boxes) or m != 13 * k: return (*flat, 1.0)
        lo, hi, hb = _vak(boxes, k); sw, _, A, n = _deel(su[unk], pt[unk], ct[unk], k, lo, hi, hb, nul, np.zeros(k, np.bool_), tries, 0.0, 1, int(rng.integers(2 ** 31)))
        return (*flat, np.nan) if sw < 20 else (A[:, :4] / sw, A[:, 4] / sw, A[:, 5:] / sw, sw / n)
    def expect_w(CF, rng, unk, k, boxes, facs, tries, target=150, most=5):
        lo, hi, hb = _vak(boxes, k); f = np.zeros((k, 262)); hf = np.zeros(k, np.bool_)
        for j, x in enumerate(facs):
            if x is not None: f[j], hf[j] = x[1], True
        sw, s2, A, _ = _deel(su[unk], pt[unk], ct[unk], k, lo, hi, hb, f, hf, tries, float(target), most, int(rng.integers(2 ** 31)))
        return None if s2 == 0 or sw * sw / s2 < 15 else (A[:, :4] / sw, A[:, 4] / sw, A[:, 5:] / sw)
    CF._expect, BF._expect_w = expect, expect_w
