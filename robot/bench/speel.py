"""Een variant van de robot tegen Ben op vaste spellen, veel processen tegelijk en hervatbaar.

  python -m bench.speel VARIANT A B MAP [K]     spellen A..B, K processen; uitvoer MAP/VARIANT.w*.jsonl
  python -m bench.speel VARIANT A B MAP K BASIS   alleen naspelen: loopt de bewaarde spellen van BASIS na en speelt pas zelf verder vanaf
                                                  de eerste andere kaart. Zonder andere kaart is het verschil precies nul en rekent Ben niet.
                                                  NASPEEL_TOT=1: alleen een andere uitkomst telt (voor ideeën over de uitkomst).
  python -m bench.speel tel MAP VARIANT [VARIANT2]   uitslag, en het gepaarde verschil met variant 2

Per spel twee tafels met hetzelfde contract: robot leider tegen Ben (RB) en Ben leider tegen robot (BR). BIEDEN en Ben tegen Ben
staan in MAP/basis.w*.jsonl (variant 'basis'), zodat elke variant dezelfde contracten krijgt.
Spellen 20000 en hoger zijn de toetsspellen: alleen voor een eindtoets, nooit om op te sturen."""
import glob, importlib, json, os, subprocess, sys, time, traceback
import numpy as np
HIER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def lees(map_, v):
    D = {}
    for f in glob.glob(os.path.join(map_, v + '.w*.jsonl')):
        for l in open(f):
            try: r = json.loads(l); D[r['i']] = r
            except ValueError: pass
    return D
def bieding(map_):
    """biedingen: 'bod' (alleen geboden) aangevuld met 'basis' (ook Ben tegen Ben)"""
    return {**lees(map_, 'bod'), **lees(map_, 'basis')}
def vergelijk(map_, a, b=None):
    from robot.player import Board, SEATS, imps
    base = bieding(map_); A = lees(map_, a); Bv = lees(map_, b) if b else None; X = []; f = sum('fout' in r for r in A.values())
    for i, r in A.items():
        g = base.get(i)
        if 'fout' in r or not g or 'calls' not in g or 'RB' not in r or (Bv is not None and (i not in Bv or 'fout' in Bv[i])): continue
        p = Board(SEATS[i % 4], g['vul'], g['calls']).pts; x = g['BB'][0] if 'BB' in g else None; q = lambda r: (int(imps(p[r['RB'][0]] - p[r['BR'][0]])),) + ((np.nan, np.nan) if x is None else (int(imps(p[r['RB'][0]] - p[x])), int(imps(p[x] - p[r['BR'][0]]))))
        X.append(q(r) if Bv is None else tuple(np.subtract(q(r), q(Bv[i]))))
    X = np.array(X, float); print(f'{a}' + (f' min {b}' if b else '') + f': {len(X)} spellen, {f} fouten')
    for k, t in enumerate(('teamwedstrijd', 'leiderspel', 'tegenspel')): y = X[:, k][~np.isnan(X[:, k])]; print(f'  {t:14s} {y.mean():+.3f} IMP per spel (se {y.std(ddof=1) / len(y) ** .5:.3f}, n {len(y)})' if len(y) > 1 else f'  {t:14s} -')
    if b and len(X) > 1:                                               # toets '+0.3 beter' tegen 'gelijk': stoppen bij 2.94 of -2.94, kijken per 50 spellen
        y = X[:, 0]; sd = max(y.std(ddof=1), 1.); print(f'  kansverhouding +0.3 tegen 0: {.3 * (y.sum() - .15 * len(y)) / sd ** 2:+.2f} (grens 2.94), sd {y.std(ddof=1):.2f}, tafels anders {np.mean([A[i][k][1] != Bv[i][k][1] for i in A if i in Bv and "RB" in A[i] and "RB" in Bv[i] for k in ("RB", "BR")]):.2f}')
    s = [r['BR'][2] + r['RB'][2] for r in A.values() if 'RB' in r]; print(f'  tijd {np.mean(s):.0f} s per spel (twee tafels)')
    return X
def werk(v, a, b, map_, k, K, sp=None, na=None):
    os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ['RDD_MSOLVER_THREADS'] = '1'; out = os.path.join(map_, f'{v}.w{k}.jsonl'); conf = os.path.join(map_, 'ben_conf'); os.makedirs(conf, exist_ok=True)
    from robot.table import Table, load_ben, deal, VULS, VB, CARDS, ben_env; import torch; torch.set_num_threads(1); ben_env.thread_env(os.environ.get('BEN_ONEDNN', '1') == '1')
    done = set(lees(map_, v)); player = load_ben('ref', conf) if v != 'bod' else None; n = 0
    if v == 'basis': TB = Table(load_ben('naive', conf), None); T = Table(player, None)
    elif v == 'bod': TB = Table(load_ben('naive', conf), None)
    else: T = importlib.import_module('bench.varianten').tafel(v, player, sp); base = bieding(map_); oud = lees(map_, na) if na else {}
    for i in range(a + k, b, K):
        if i in done or (na and 'RB' not in oud.get(i, {})): continue
        h, dl, vul = deal(i), i % 4, VULS[VB[i % 16]]
        try:
            if v == 'bod': r = dict(i=i, vul=vul, calls=TB.bid(h, dl, vul))
            elif v == 'basis':
                calls = TB.bid(h, dl, vul); r = dict(i=i, vul=vul)
                if any(c not in ('PASS', 'X', 'XX') for c in calls): r['calls'] = calls; t, c, s = T.play(h, dl, vul, calls); r['BB'] = [t, ''.join(CARDS[x] for _, x in c), s]
            else:
                if i not in base: base = bieding(map_)
                g = base.get(i)
                if g is None or 'calls' not in g or all(c in ('PASS', 'X', 'XX') for c in g['calls']): continue
                if os.environ.get('ALLEEN') and (os.environ['ALLEEN'] == 'SA') != ([c for c in g['calls'] if c not in ('PASS', 'X', 'XX')][-1][1] == 'N'): continue      # SA of TROEF
                r = dict(i=i)
                if getattr(T.robot, 'startben', 0): T.robot.dwang = oud[i]['RB'][1][:2]
                for n_, (key, d, f) in enumerate((('RB', 'robot', 'ben'), ('BR', 'ben', 'robot'))):
                    if na and os.environ.get('KANT') and key != os.environ['KANT']: r[key] = [*oud[i][key][:2], 0.]; r[key + 'v'] = 52; continue      # een idee voor een kant: de andere tafel blijft zoals hij was
                    T.sleutel = (i, n_) if v != 'ziener' else None; t0 = time.time(); B = None
                    if na:
                        tot = int(os.environ.get('NASPEEL_TOT', 52)); x = oud[i][key][1]; T.log = []; B, vast = (None, None) if tot == 1 and key == 'RB' else T.volg(h, dl, vul, g['calls'], [x[j:j + 2] for j in range(0, 104, 2)], key == 'RB', tot)
                        if vast is None: r[key] = [*oud[i][key][:2], round(time.time() - t0, 1)]; r[key + 'v'] = 52
                    if key not in r:
                        t, c, _ = T.play(h, dl, vul, g['calls'], d, f, na=(B, vast) if B else None); r[key] = [t, ''.join(CARDS[x] for _, x in c), round(time.time() - t0, 1)]
                        if B: r[key + 'v'] = len(vast) - 1
                    r[key + 'l'] = [[p, y.get('los', -1), y.get('n', 0), y.get('seconds', 0), y.get('plan_s', 0), *([y['spiegel'][2] if y['spiegel'][0] != y['spiegel'][1] else 0] if 'spiegel' in y else [])] for p, _, _, y in T.log]
        except Exception as e: r = dict(i=i, fout=repr(e)[:300], tb=traceback.format_exc()[-1500:])
        with open(out, 'a') as o: o.write(json.dumps(r) + '\n')
        ben_env.trim_heap(); n += 1
        if n >= (6 if v != 'bod' else 400): sys.exit(3)                                       # Ben lekt geheugen: opnieuw beginnen
def main(v, a, b, map_, K=7, na=None):
    """De robot (netten, tabellen) een keer laden en dan splitsen: de processen delen dat geheugen. Ben laadt elk proces zelf."""
    os.makedirs(map_, exist_ok=True); os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ['RDD_MSOLVER_THREADS'] = '1'; sp = None
    if v not in ('basis', 'bod', 'ziener'):
        import gc, torch; torch.set_num_threads(1); torch.set_num_interop_threads(1)
        from bench import varianten; sp = varianten.speler(v); varianten.warm(sp); gc.collect(); gc.freeze()
    d, D = map(int, os.environ.get('DEEL', '0/1').split('/')); P = {k: None for k in range(K) if k % D == d}; bad = {}; nr = {}      # DEEL=d/D: alleen de processen van deze machine
    while P:
        for k in list(P):
            if P[k] is not None:
                pid, st = os.waitpid(P[k], os.WNOHANG)
                if not pid: continue
                rc = os.waitstatus_to_exitcode(st)
                if rc == 0: del P[k]; continue
                if rc != 3:
                    bad[k] = bad.get(k, 0) + 1; print('proces', k, 'stopte met', rc, flush=True)
                    if bad[k] > 5: del P[k]; continue
            nr[k] = nr.get(k, -1) + 1; pid = os.fork()
            if not pid:
                f = os.open(os.path.join(map_, f'{v}.w{k}.log'), os.O_CREAT | os.O_WRONLY | os.O_APPEND); os.dup2(f, 1); os.dup2(f, 2); rc = 1
                try:
                    if sp is not None: from rdd import msolver; msolver._pool = None; sp.gen.manual_seed(k + 100 * nr[k]); sp.rng = np.random.default_rng(k + 100 * nr[k])
                    werk(v, a, b, map_, k, K, sp, na); rc = 0
                except SystemExit as e: rc = e.code or 0
                except BaseException: traceback.print_exc()
                finally: sys.stdout.flush(); os._exit(rc)
            P[k] = pid
        time.sleep(1)
    print('klaar', v, flush=True)
if __name__ == '__main__':
    x = sys.argv[1:]; sys.path.insert(0, HIER)
    if len(x) > 3 and x[0] not in ("tel", "_werk"): x[3] = os.path.abspath(x[3])
    if x[0] == "tel": vergelijk(*x[1:])
    elif x[0] == '_werk': werk(x[1], int(x[2]), int(x[3]), x[4], int(x[5]), int(x[6]))
    else: main(x[0], int(x[1]), int(x[2]), x[3], int(x[4]) if len(x) > 4 else 7, x[5] if len(x) > 5 else None)
