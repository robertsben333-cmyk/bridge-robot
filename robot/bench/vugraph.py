"""De robot op de stoel van de expert: echte vugraph-spellen, de echte bieding, en bij elke kaart de vraag wat de robot zou spelen.

  python -m bench.vugraph haal LINMAP                    haalt de gekozen segmenten van bridgebase.com (een keer, rustig aan)
  python -m bench.vugraph maak LINMAP MAP                lin-bestanden naar MAP/tafels.jsonl, zonder namen, elk spel met beide zalen
  python -m bench.vugraph speel VARIANT A B MAP [K]      tafels A..B; uitvoer MAP/VARIANT.w*.jsonl
  python -m bench.vugraph tel MAP VARIANT [VARIANT2] [ruw]  telt een herhaalde vergissing van de robot een keer; ruw: elke keer

De robot krijgt wat de expert zag: eigen hand, dummy, bieding en de kaarten tot dan toe. De spelers aan tafel reageren niet op de robot, dus
speelt hij niet verder: beide kaarten worden gewogen op het echte spel (double dummy, in IMP's). Dat is per kaart niet eerlijk en gemiddeld wel;
het ziet geen misleiding en geen waarde van seinen. Alleen kaarten tot een claim en alleen posities waar het uitmaakt."""
import glob, json, os, re, sys, time, urllib.request
import numpy as np
from bench.speel import HIER, lees
RDD = os.path.join(HIER, '..', 'rdd', 'bench')
VAN = 88063                                                          # segmenten vanaf 15 december 2026: na alle leergegevens (netten tot en met 14/15 december, biedtabellen tot 87955)
def haal(m, tot=88157):
    """alles van VAN tot en met tot; oudere segmenten zijn niet schoon: v10.3 zag WBF-uitslagen en de biedtabellen alle vugraph tot 87955"""
    os.makedirs(m, exist_ok=True)
    for i in range(VAN, int(tot) + 1):
        f = f'{m}/{i}.lin'
        if os.path.exists(f): continue
        try: b = urllib.request.urlopen(urllib.request.Request(f'https://www.bridgebase.com/tools/vugraph_linfetch.php?id={i}', headers={'User-Agent': 'bridge-research'}), timeout=60).read()
        except Exception as e: print(i, e); continue
        if b.count(b'qx|') > 1: open(f, 'wb').write(b)
        time.sleep(1.5)
def maak(lin, m):
    sys.path.insert(0, RDD); import lin2tables as L; from robot.player import Board, SEATS, CARDS, CI, SU, O; T = []; weg = {}
    def mis(w): weg[w] = weg.get(w, 0) + 1
    for f in sorted(glob.glob(f'{lin}/*.lin')):
        tok = open(f, encoding='latin-1').read().replace('\r', '').replace('\n', '').split('|'); seg = int(os.path.basename(f)[:-4]); kaart = {}; cur = None
        for k, v in zip(tok[::2], tok[1::2]):
            k = k.strip()
            if k == 'qx': x = re.match(r'([oc])(\d+)', v); cur = kaart.setdefault(('Open' if x[1] == 'o' else 'Closed', int(x[2])), []) if x else None
            elif k == 'pc' and cur is not None: cur.append(v.strip().upper().replace('10', 'T'))
        for r in L.read_lin(f, {}):
            pl = kaart.get((r['room'], r['board']), [])
            if r['scoring'] != 'IMPs': mis('geen viertallen'); continue
            if not r['auction'] or not pl: mis('geen bieding of kaarten'); continue
            h = [[SU[j] + y for j, s in enumerate(x.split('.')) for y in s] for x in r['deal_pbn'][2:].split(' ')]
            try: B = Board(r['dealer'], r['vul'], r['auction'].split(), 'IMPs')
            except Exception: mis('bieding'); continue
            if B.dec != r['declarer'] or r['contract'] != f"{B.level}{B.strain}" + 'X' * B.dbl: mis('contract anders dan bieding'); continue
            try: se = O._rdd_play().history_seats(pl, O._rdd_play().LHO[B.dec], B.trump)[0]; over = [set(x) for x in h]
            except Exception: mis('kaarten'); continue
            ok = len(set(pl)) == len(pl) <= 52
            for p, c in enumerate(pl):
                w = SEATS.index(se[p]); led = pl[p // 4 * 4][0]
                if not ok or c not in over[w] or (c[0] != led and any(y[0] == led for y in over[w])): ok = False; break
                over[w].discard(c)
            if not ok: mis('kaart klopt niet'); continue
            T.append(dict(i=len(T), seg=seg, bord=r['board'], zaal=r['room'], dealer=r['dealer'], vul=r['vul'], calls=r['auction'].split(), deal=r['deal_pbn'], contract=r['contract'], dec=B.dec, kaarten=''.join(pl), slagen=r['tricks']))
    import hashlib; half = lambda t: int(hashlib.md5(t['deal'].encode()).hexdigest(), 16) % 2      # eerst de oefenhelft, dan de toetshelft (alleen voor een eindtoets); een spel nooit in allebei
    T.sort(key=lambda t: (half(t), t['deal'], t['zaal']))
    for i, t in enumerate(T): t['i'] = i
    print('oefenhelft: tafels 0 tot', sum(1 - half(t) for t in T))
    os.makedirs(m, exist_ok=True); open(f'{m}/tafels.jsonl', 'w').writelines(json.dumps(t) + '\n' for t in T)
    print(len(T), 'tafels,', len({t['deal'] for t in T}), 'spellen, kaarten per tafel', round(np.mean([len(t['kaarten']) / 2 for t in T]), 1), 'weg:', weg)
def tafels(m): return [json.loads(l) for l in open(f'{m}/tafels.jsonl')]
def werk(v, a, b, m, k, K, P):
    import zlib; from robot.player import Board, SEATS, SU, FP, dds, imps; from rdd import msolver; msolver._pool = None; R = P.R; klok = [0.]; f0 = dds.solve
    def gemeten(*a, **k):
        t = time.time(); r = f0(*a, **k); klok[0] += time.time() - t; return r
    dds.solve = gemeten; klaar = set(lees(m, v)); T = tafels(m)[a:b][k::K]
    for t in T:
        if t['i'] in klaar: continue
        try:
            B = Board(t['dealer'], t['vul'], t['calls'], 'IMPs', 'mens'); H = {z: [SU[j] + y for j, s in enumerate(x.split('.')) for y in s] for z, x in zip(SEATS, t['deal'][2:].split(' '))}; pl = [t['kaarten'][j:j + 2] for j in range(0, len(t['kaarten']), 2)]; du = R.PARTNER[B.dec]; se, win, _ = R.history_seats(pl, R.LHO[B.dec], B.trump); n = min(len(pl), 48); rows = []; t0 = time.time(); klok[0] = 0.
            for p, r in enumerate(dds.solve([FP._position(R, H, B.dec, B.strain, B.trump, pl[:p]) for p in range(n)])):
                if max(r.values()) == min(r.values()): continue
                mv = se[p]; decl = mv in (B.dec, du); vw = B.dec if decl else mv; z = zlib.crc32(f"{t['i']}.{p}".encode()); P.pool = {}; P.gen.manual_seed(z); P.rng = np.random.default_rng(z)
                c = (P.lead(B, H[mv]) if not p else P.card(B, {vw: H[vw], du: H[du]}, pl[:p]))[0]; won = sum(x in (B.dec, du) for x in win[:p // 4]); st = lambda x: B.pts[won + (r[x] if decl else 13 - p // 4 - r[x])]; be = max(r, key=r.get); q = lambda x, y: int(imps(st(x) - st(y))) * (1 if decl else -1)
                rows.append([p, 'uitkomst' if not p else 'leider' if decl else 'tegen', c, pl[p], max(r.values()) - r[c], max(r.values()) - r[pl[p]], q(c, pl[p]), q(c, be), q(pl[p], be)])
            u = dict(i=t['i'], sa=B.strain == 'N', rows=rows, t=round(time.time() - t0, 1), dd=round(klok[0], 1))
        except Exception as e: import traceback; u = dict(i=t['i'], fout=repr(e)[:300], tb=traceback.format_exc()[-800:])
        with open(f'{m}/{v}.w{k}.jsonl', 'a') as o: o.write(json.dumps(u) + '\n')
def speel(v, a, b, m, K=4):
    os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ['RDD_MSOLVER_THREADS'] = '1'; import torch; torch.set_num_threads(1); from bench import varianten; P = varianten.speler(v); varianten.warm(P); Q = []; a, b, K = int(a), int(b), int(K)
    for k in range(K):
        pid = os.fork()
        if not pid:
            rc = 1
            try: werk(v, a, b, m, k, K, P); rc = 0
            except BaseException: import traceback; traceback.print_exc()
            finally: sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
        Q.append(pid)
    if any([os.waitstatus_to_exitcode(os.waitpid(q, 0)[1]) for q in Q]): sys.exit('een proces stopte')
def zetels(t):
    """zetel (0..3, NOZW) van elke gespeelde kaart, zonder de rekencode te laden"""
    pl = [t['kaarten'][j:j + 2] for j in range(0, len(t['kaarten']), 2)]; tr = t['contract'][1]; w = ('NESW'.index(t['dec']) + 1) % 4; uit = []; hoog = lambda c, led: (c[0] == tr, c[0] == led, -'AKQJT98765432'.index(c[1]))
    for q in range(0, len(pl), 4):
        s = pl[q:q + 4]; uit += [(w + k) % 4 for k in range(len(s))]; w = (w + max(range(len(s)), key=lambda k: hoog(s[k], s[0][0]))) % 4
    return uit
def eenmalig(t, r):
    """De expert speelt door alsof de robot zijn fout niet maakte, dus dezelfde fout komt bij elke volgende kaart terug. Per zetel en kleur van de
    gekozen kaart telt daarom alleen het grootste verlies van de robot; bij de andere keren geldt hij als foutloos. Fouten van de expert zijn echt
    gemaakt en tellen allemaal."""
    se = zetels(t); groep = {}; rows = [list(x) for x in r['rows']]
    for j, x in enumerate(rows):
        if x[4] > 0: groep.setdefault((se[x[0]], x[2][0]), []).append(j)
    for js in groep.values():
        k = min(js, key=lambda j: (rows[j][7], -rows[j][4], j))
        for j in js:
            if j != k: rows[j][4] = 0; rows[j][6] = -rows[j][8]; rows[j][7] = 0
    return {**r, 'rows': rows}
def tel(m, v, v2=None, ruw=None):
    if v2 == 'ruw': v2, ruw = None, 'ruw'
    T = {t['i']: t for t in tafels(m)}; een = (lambda D: D) if ruw else lambda D: {i: eenmalig(T[i], r) if 'rows' in r else r for i, r in D.items()}; A = een(lees(m, v)); C = een(lees(m, v2)) if v2 else None; dd = [r['dd'] / max(r['t'], .1) for r in A.values() if 'dd' in r]; print(f'open kaarten oplossen: {np.mean(dd):.0%} van de tijd') if dd else None; print('elke vergissing telt elke keer' if ruw else 'herhaalde vergissing telt een keer'); I = [i for i, r in A.items() if 'rows' in r and (C is None or 'rows' in C.get(i, {}))]; sp = [T[i]['deal'] for i in I]; U = sorted(set(sp)); g = np.array([U.index(x) for x in sp])
    print(f"{v}: {len(I)} tafels, {len(U)} spellen, {sum('fout' in r for r in A.values())} fouten, {np.mean([A[i]['t'] for i in I]):.0f} s per tafel; per tafel, + is beter voor de robot (standaardfout, per spel gegroepeerd)")
    def rij(naam, f, w):
        y = np.array([sum(f(x) for x in A[i]['rows'] if w(x)) - (sum(f(x) for x in C[i]['rows'] if w(x)) if C else 0) for i in I], float); d = y - y.mean(); return f'{naam} {y.mean():+.3f} ({(np.bincount(g, d, len(U)) ** 2).sum() ** .5 / len(I):.3f})'
    for s in ('leider', 'uitkomst', 'tegen'):
        for sa in (None, True, False):
            w = lambda x: x[1] == s; J = I; I_, g_ = I, g; k = [j for j, i in enumerate(I) if sa is None or A[i]['sa'] == sa]; I = [I_[j] for j in k]; g = g_[k]
            r = [x for i in I for x in A[i]['rows'] if w(x)]; print(f"  {s:9s}{ {None: 'alles', True: 'sans', False: 'troef'}[sa]:6s}", rij('IMP tegen de expert' if not C else f'IMP tegen {v2}', lambda x: x[6], w), rij('  slagen', lambda x: x[5] - x[4], w), f"  zelfde kaart {np.mean([x[2] == x[3] for x in r]):.0%}  fout robot {np.mean([x[4] > 0 for x in r]):.1%} expert {np.mean([x[5] > 0 for x in r]):.1%}  ({len(r) / len(I):.1f} beslissingen per tafel)"); I, g = I_, g_
if __name__ == '__main__': {'haal': haal, 'maak': maak, 'speel': speel, 'tel': tel}[sys.argv[1]](*sys.argv[2:])
