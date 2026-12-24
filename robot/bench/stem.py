"""Afstellen op de bank zonder opnieuw te rekenen: python -m bench.stem MAP VARIANT
Verwacht verlies: wat de speler zelf denkt te verliezen als zijn trekking klopt; echt verlies: op het echte spel."""
import sys
import numpy as np
from bench.bank import laad
IMP = np.array([15, 45, 85, 125, 165, 215, 265, 315, 365, 425, 495, 595, 745, 895, 1095, 1295, 1495, 1745, 1995, 2245, 2495, 2995, 3495, 3995]); imps = lambda d: np.sign(d) * np.searchsorted(IMP, np.abs(d), side='right')
def util(T, w, pts): d = float((np.einsum('cnt,n->t', T, w) / len(T)) @ pts); return np.einsum('cnt,t,n->c', T, imps(pts - d), w)
def rijen(D):
    for i, x in D.items():
        for r in x['rows']:
            if r['T'] is None or r['DD'] is None or not r['reps'] or any(c not in r['echt'] for c in r['reps']): continue
            s = 1 if r['rol'] == 'leider' else -1; T = r['T'].astype(float); T /= T.sum(-1, keepdims=True); w = r['w']; pts = x['pts']; dd = np.clip(r['DD'].astype(int), 0, 13); e = np.array([r['echt'][c] for c in r['reps']]); b = max(s * np.array(list(r['echt'].values())))
            q = dict(i=i, p=r['p'], rol=r['rol'], nt=r['nt'], trk=b - s * e, imp=np.abs(imps(pts[int(s * b)] - pts[e])).astype(float), vk=s * util(T, w, pts), du=s * util(np.eye(14)[dd], w, pts), vt=s * np.einsum('cnt,t,n->c', T, np.arange(14.), w), dt=s * (dd @ w), hum=np.log(np.clip([r['hum'].get(c, 1e-3) for c in r['reps']], 2e-3, 1)), dd=dd, w=w, s=s, ben=r['vben'], iben=r['iben'])
            q['sd'] = s * dd; yield q
def main(map_, v):
    Q = list(rijen(laad(map_, v)))
    for rol in ('uitkomst', 'leider', 'tegen'):
        G = [q for q in Q if q['rol'] == rol]; I = sorted({q['i'] for q in G}); n = len(I); ix = {i: k for k, i in enumerate(I)}
        def ev(f):
            a = np.zeros((n, 2))
            for q in G: k = int(np.argmax(f(q))); a[ix[q['i']]] += q['trk'][k], q['imp'][k]
            return a
        h = 1.0 if rol == 'uitkomst' else .1; nu = lambda q: q['vk'] + q['du'] + 2 * h * .2 * q['hum']; base = ev(nu); ver = np.zeros(n); echt = np.zeros(n); wil = np.zeros(n)
        for q in G: k = int(np.argmax(nu(q))); m = q['sd'].max(0); ver[ix[q['i']]] += (m - q['sd'][k]) @ q['w']; echt[ix[q['i']]] += q['trk'][k]; wil[ix[q['i']]] += q['trk'].mean()
        print(f'\n{rol} {n} spellen {len(G)} besl. | Ben {sum(q["ben"] for q in G) / n:.3f} sl {sum(q["iben"] for q in G) / n:.3f} imp | willekeurig {wil.mean():.3f} | verwacht {ver.mean():.3f} echt {echt.mean():.3f} (se {echt.std() / n ** .5:.3f})')
        F = {'nu': nu, 'vk': lambda q: q['vk'], 'dd': lambda q: q['du'], 'vk slagen': lambda q: q['vt'], 'dd slagen': lambda q: q['dt'], 'mens': lambda q: q['hum']}
        for a in (.5, 2., 4.): F[f'vk+{a}dd'] = lambda q, a=a: q['vk'] + a * q['du'] + 1e-3 * q['hum']
        for a in (.5, 1., 2.): F[f'nu+{a}slag'] = lambda q, a=a: nu(q) + a * (q['vt'] + q['dt'])
        for a in (0., .1, .3, .6): F[f'mens {a}'] = lambda q, a=a: q['vk'] + q['du'] + a * q['hum'] + 1e-4 * q['hum']
        for k, f in F.items(): a = ev(f); d = a - base; se = d.std(0) / n ** .5; print(f'  {k:12s} {a[:, 0].mean():.3f} sl {a[:, 1].mean():.3f} imp | t.o.v. nu {d[:, 0].mean():+.3f} ({se[0]:.3f}) sl {d[:, 1].mean():+.3f} ({se[1]:.3f}) imp')
if __name__ == '__main__': main(*sys.argv[1:])
