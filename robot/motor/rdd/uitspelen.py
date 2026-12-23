"""Uitspelen: elke kandidaat-kaart van wie aan zet is (leider of dummy) volledig uitspelen op verse verdelingen, met
herplannen: bij elke volgende keuze van de leider zoekt Technisch afspelen opnieuw, op verdelingen die passen bij alles
wat tot dan toe gespeeld is. De tegenspelers spelen per verdeling hun double dummy-beste kaart (de laagste bij gelijk).

Waarom: het getal van één zoektocht over een vaste steekproef is te hoog voor lijnen die keuzes uitstellen. Na de laatste
keuze rekent de zoektocht double dummy verder en weet de leider dan te veel; met weinig verdelingen past een lijn zich
bovendien aan de steekproef aan. De beslissingen per stap zijn wel goed. Uitspelen meet daarom wat een kaart werkelijk
oplevert (3SA van 15-12-2026: zoektocht ♠A/♥7 bovenaan; uitgespeeld ♣A 70%, ♣3 48%, ♥7 43%, ♠A 38%).

Kandidaten: de beste vier kaarten van een gewone zoektocht (met wie daarmee gelijk staat). Verdeling na verdeling speelt
elke kandidaat uit; vanaf 8 verdelingen valt een kaart af zodra de beste er gepaard aantoonbaar (z > 2) boven ligt. Stopt
als één kaart over is, als de verdelingen op zijn of als de tijd op is. Eén zoektocht tegelijk: de motor gebruikt zelf alle
kernen (vier tegelijk vochten om dezelfde kernen en waren samen trager). Beslissingen die in meer verdelingen gelijk
zijn, worden één keer gezocht.
"""
import hashlib, math, time
import numpy as np

from . import technisch as T, dds, progress
from . import deal as DL

SEATS = 'NESW'; RANKS = 'AKQJT98765432'
DECIDE_S = 15.0        # hoogstens zoveel seconden per beslissing van de leider (dan de laatste volledige diepte)
CAND_S = 60.0          # idem voor de zoektocht die de kandidaten kiest

# Linux (glibc): elke zoektocht start nieuwe threads, en wat die vrijgeven gaat niet terug naar het systeem. Uitspelen doet
# honderden zoektochten en groeide zo ~130 MB per verdeling (Roth 23 werd gestopt voor geheugengebrek). Hoogstens twee
# pools en na elke zoektocht teruggeven: ~10-30 MB per verdeling, afvlakkend. Windows heeft een andere verdeler.
try:
    import ctypes, sys as _sys
    _LIBC = ctypes.CDLL('libc.so.6') if _sys.platform.startswith('linux') else None
    if _LIBC is not None:
        _LIBC.mallopt(-8, 2)                     # M_ARENA_MAX
except Exception:
    _LIBC = None


def _trim():
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass


def _winner(trick, first, strain):
    b = 0
    for k in range(1, 4):
        c, w = trick[k], trick[b]
        if (c[0] == w[0] and RANKS.index(c[1]) < RANKS.index(w[1])) or (strain != 'N' and c[0] == strain and w[0] != strain):
            b = k
    return SEATS[(SEATS.index(first) + b) % 4]


class Planner:
    """De keuzes van de leider: per gespeelde reeks één zoektocht (gedeeld over verdelingen en kandidaten)."""

    def __init__(self, known_hands, contract, declarer, played, constraints, n_search, depth, seed, budget=DECIDE_S):
        self.args = (known_hands, contract, declarer, list(played), constraints)
        self.n, self.depth, self.seed, self.budget = n_search, depth, seed, budget
        self.shallow = 0                            # beslissingen die de tijd niet tot de volle diepte haalden
        self.memo = {}; self.searches = 0; self.fails = 0

    def decide(self, hist):
        key = tuple(hist)
        if key in self.memo:
            return self.memo[key]
        kh, con, dec, played, cons = self.args
        sd = (int(hashlib.md5(' '.join(hist).encode()).hexdigest()[:8], 16) + self.seed) % (2 ** 31)
        card = None
        try:
            st, known, worlds, info = T.setup(kh, con, dec, played + list(hist), cons, self.n, sd)
            S = T.Search(worlds, known, info['declarer'], info['strain'], info['need'], st, depth=self.depth, defence='adv_opt')
            S.keep_all = True
            cls = T.groups(S.legal_known(st), st.gone - set(st.trick))
            if len(cls) == 1:
                card = cls[0][0]
            else:
                order = None; rows = None; dl = time.time() + self.budget
                for d in range(1, self.depth + 1):
                    try:                            # diepte 1 rekent altijd af; daarna telt een diepte alleen als hij af is
                        rows = S.run(d, None if d == 1 else dl, order=order)
                    except T.OutOfTime:
                        self.shallow += 1; break
                    except ValueError:
                        self.fails += 1; break
                    order = {r['card']: r['p_tech'] for r in rows if r['p_tech'] is not None}
                    if time.time() > dl:
                        if d < self.depth: self.shallow += 1
                        break
                self.searches += 1
                card = rows[0]['card'] if rows else cls[0][0]
        except progress.Cancelled:
            raise
        except Exception:
            self.fails += 1
        self.memo[key] = card; _trim()
        return card


def _playout(world, st, known, info, first_card, planner):
    """1 als het contract in deze verdeling maakt, anders 0."""
    side = {info['declarer'], DL.PARTNER[info['declarer']]}; strain = info['strain']; need = info['need']
    rem = {s: sorted(known[s]) if s in known else sorted(set(world[s]) - set(st.gone)) for s in SEATS}
    first, trick, won, hist = st.leader, list(st.trick), st.won, []
    while True:
        mover = SEATS[(SEATS.index(first) + len(trick)) % 4]
        if won >= need:
            return 1
        if won + len(rem[mover]) < need:
            return 0
        if mover in side:
            c = first_card if not hist else planner.decide(hist)
            if c is None or c not in rem[mover]:          # zoektocht mislukt: speel de laagste legale kaart
                legal = [x for x in rem[mover] if not trick or x[0] == trick[0][0]] or rem[mover]
                c = max(legal, key=lambda x: RANKS.index(x[1]))
        else:
            r = dds.solve([dict(remain={s: list(v) for s, v in rem.items()}, strain=strain, first=first, trick=list(trick))],
                          solutions=3, label='uitspelen: double dummy')[0]
            b = max(r.values()); c = max((x for x, v in r.items() if v == b), key=lambda x: (RANKS.index(x[1]), x[0]))
        rem[mover] = [x for x in rem[mover] if x != c]; trick.append(c); hist.append(c)
        if len(trick) == 4:
            w = _winner(trick, first, strain); won += (w in side); first, trick = w, []


def _candidates(known_hands, contract, declarer, played, constraints, n_search, depth, seed, k):
    """De beste k kaarten (plus wie daarmee gelijk staat, hoogstens k + 2) volgens een gewone zoektocht, met double
    dummy-dominantie: zo valt het uitspelen niet weg aan kaarten die geen kanshebber zijn."""
    st, known, worlds, info = T.setup(known_hands, contract, declarer, played, constraints, n_search, seed + 104729)
    S = T.Search(worlds, known, info['declarer'], info['strain'], info['need'], st, depth=depth, defence='adv_opt')
    S.keep_all = False
    rows = None; order = None; dl = time.time() + CAND_S
    for d in range(1, depth + 1):
        try:
            rows = S.run(d, None if d == 1 else dl, order=order)
        except (ValueError, T.OutOfTime):
            break
        order = {r['card']: r['p_tech'] for r in rows if r['p_tech'] is not None}
        if time.time() > dl:
            break
    if not rows:
        return None
    # niet doorzochte kaarten (p_tech None) tellen mee met hun double dummy-bovengrens: double dummy-gedomineerd zegt
    # niets over single dummy, en anders blijft soms maar één kandidaat over
    val = lambda r: r['p_tech'] if r['p_tech'] is not None else r['p_tech_max'] - 1e-6
    rows.sort(key=lambda r: -val(r))
    cut = val(rows[min(k, len(rows)) - 1]) - 0.02
    return [r['card'] for r in rows if val(r) >= cut][:k + 2]


def run(known_hands, contract, declarer, played, constraints=None, n_play=48, n_search=24, depth=6, seed=0,
        time_limit=1800.0, k=4, z_drop=2.0, min_n=8, mem_gb=None, **_):
    from . import rengine
    import gc
    t0 = time.time(); deadline = t0 + float(time_limit)
    if mem_gb:
        rengine.lib(); rengine.set_mem(mem_gb)
    st, known, fresh, info = T.setup(known_hands, contract, declarer, played, constraints, n_play, seed + 7919)
    probe = T.Search(fresh[:1], known, info['declarer'], info['strain'], info['need'], st)
    if st.mover not in probe.side:
        raise DL.InputError('uitspelen rekent voor de leider: de leider of de dummy moet aan zet zijn')
    groups = {g[0]: g for g in T.groups(probe.legal_known(st), st.gone - set(st.trick))}
    progress.report('uitspelen: kandidaten zoeken', 0, 1)
    cands = list(groups) if len(groups) <= k else (_candidates(known_hands, contract, declarer, played, constraints,
                                                                 n_search, min(depth, 4), seed, k) or list(groups))
    cands = [c for c in cands if c in groups]
    planner = Planner(known_hands, contract, declarer, played, constraints, n_search, depth, seed)
    res = {c: [] for c in cands}; alive = list(cands); dropped = {}; reason = 'verdelingen op'; rounds = []
    for i, w in enumerate(fresh):
        progress.report(f'uitspelen ({len(alive)} kaarten)', i, len(fresh))
        if time.time() > deadline:
            reason = 'tijd'; break
        try:
            for c in alive:
                if i and time.time() > deadline:  # ook midden in een verdeling: die telt dan niet
                    raise TimeoutError
                res[c].append(_playout(w, st, known, info, c, planner))
        except (progress.Cancelled, TimeoutError) as e:
            for c in alive:                       # een half gespeelde verdeling telt niet
                del res[c][i:]
            if i == 0:
                raise
            reason = 'afgebroken' if isinstance(e, progress.Cancelled) else 'tijd'; break
        n = i + 1; gc.collect()
        score = {c: float(np.mean(res[c])) for c in alive}
        alive.sort(key=lambda c: -score[c]); best = alive[0]
        if n >= min_n:                            # gepaard: dezelfde verdelingen voor elke kaart
            a = np.array(res[best], float)
            for c in alive[1:]:
                d = a - np.array(res[c], float); se = d.std(ddof=1) / math.sqrt(n)
                z = (d.mean() / se) if se > 0 else (float('inf') if d.mean() > 0 else 0.0)
                if z > z_drop:
                    dropped[c] = n
            alive = [c for c in alive if c not in dropped]
        rounds.append(dict(n=n, cards=len(alive), best=best, p=round(score[best], 3), seconds=round(time.time() - t0, 1)))
        if len(alive) == 1 and len(cands) > 1:
            reason = 'vast'; break
    rows = []
    for c in cands:
        v = np.array(res[c], float); n = len(v); p = float(v.mean()) if n else None
        rows.append(dict(card=c, cards=groups[c], n=n, p=None if p is None else round(p, 4), dropped=dropped.get(c),
                         moe=None if not n else round(1.96 * math.sqrt(max(p * (1 - p), 0.0) / n), 4)))
    rows.sort(key=lambda r: (r['dropped'] is not None, -(r['p'] or 0)))
    return dict(cards=rows, candidates=len(cands), legal=len(groups), rounds=rounds[-1:] if rounds else [], reason=reason,
                layouts=len(fresh), searches=planner.searches, fails=planner.fails, shallow=planner.shallow, decide_s=planner.budget, n_search=n_search, depth=depth,
                seconds=round(time.time() - t0, 1), mover=st.mover, declarer=info['declarer'])

def analyse(known_hands, contract, declarer, played, constraints=None, n=48, n_search=24, depth=6, seed=0, time_limit=900.0,
            mem_gb=None, workers=4, **_):
    """Voor de app (/api/uitspelen): zelfde vraag als Technisch afspelen, plus het aantal verdelingen om op uit te spelen."""
    from . import rengine
    T.vergeet()                                    # caches van Technisch afspelen: anders telt hun geheugen hier mee
    rengine.lib(); budget = rengine.set_mem(mem_gb); mem_gb = None
    with progress.cancellable():
        r = run(known_hands, contract, declarer, played, constraints, n_play=int(n), n_search=int(n_search), depth=int(depth),
                seed=int(seed), time_limit=float(time_limit))
    r['mem_gb'] = budget
    return r
