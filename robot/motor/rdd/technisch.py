"""Technisch afspelen: per kaart van de leider de technische kans (de beste speellijn tegen verdedigers die alle
kaarten zien) en de realistische kans (dezelfde lijn tegen verdedigers die alleen hun eigen kaarten zien en fouten
maken). Een eigen onderdeel: het verandert niets aan play.py, options.py of de andere vragen van de app.

Technische kans: alpha-mu-zoeken (Cazenave & Ventos 2019) over een vaste set geschudde verdelingen.
  * De leider kiest een kaart voor alle verdelingen tegelijk; hij weet niet in welke verdeling hij zit. Zo verdwijnt
    strategy fusion: een dubbele snit is een gok van 50%, geen 100%.
  * De verdedigers zien alles en kiezen per verdeling de kaart die het slechtst is voor de leider (double dummy).
    Tussen gelijkwaardige honneurs (QJ, KQ) kiezen ze willekeurig, zoals de boeken rekenen (restricted choice).
    Elke verdeling telt daarvoor als TOK gelijke stukjes, die bij zo'n keuze over de kaarten worden verdeeld.
  * Na `depth` echte beslissingen van de leider (een gedwongen kaart telt niet) volgt double dummy.
  Per knoop een Pareto-front: de verzamelingen verdelingen die een vaste strategie wint. Bij de leider de vereniging
  van de fronts van zijn kaarten (gedomineerde verzamelingen vallen af); bij de verdedigers per verdeling: gewonnen
  als hij gewonnen is na elke kaart die de verdediger in die verdeling kan kiezen.

Realistische kans: dezelfde strategieboom, met per verdeling de kaartkeuze van de verdedigers uit het model per
kaart (Vkaart, getraind op wat verdedigers in vugraph speelden: eigen zicht en fouten zitten erin), aan het eind van
de boom de maakkans van Vkaart, en verdelingen gewogen naar de kaarten die de tegenspelers al speelden.
"""
import contextlib, hashlib, itertools, json, math, os, time
import numpy as np

from . import deal as DL
from . import play as PLAY
from . import dds, progress

SEATS, SUITS, RANKS = DL.SEATS, DL.SUITS, DL.RANKS
HON = set('AKQJT')
RC_RUN = 3                     # restricted choice alleen in een rij van hoogstens zoveel gelijkwaardige kaarten (VB, HVB)
TOK = 12                       # stukjes per verdeling (deelbaar door 2, 3, 4)
FULL = (1 << TOK) - 1
OPT = {'tt': True, 'skip': True, 'alpha': True, 'keep_all': False}   # versnellingen (voor tests uit te zetten)
TT_MAX = 400000                # transpositietabel: hoogstens zoveel knopen, daarna opnieuw
FRONT_MAX = 24                 # hoogstens zoveel verzamelingen per front (de zwaarste blijven)
PREFETCH_LEVELS = 16            # zoveel kaarten vooruit rekent DDS in een batch
PREFETCH_CAP = 6000            # hoogstens zoveel posities per vooruitberekening
DEFENCE = 'adv_opt'              # random: willekeurig tussen even goede kaarten (na ADV_TRICKS); adv_opt: vijandig tussen de
                               # double dummy-beste kaarten; adv_all: vijandig tussen alle legale kaarten (zoals Lockhart)
LEAF = 'sd'                    # dd: double dummy aan de bladeren; sd: double dummy na de single dummy-lijn per kleur
ADV_TRICKS = 1                 # zoveel slagen vanaf de wortel kiest de verdediging vijandig tussen even goede kaarten


def _rk(c):
    return RANKS.index(c[1])


def _bits(x):
    out = []
    while x:
        b = x & -x; out.append(b.bit_length() - 1); x ^= b
    return out


def _split(bl, k):
    """Verdeel een lijst stukjes zo gelijk mogelijk over k delen."""
    return [bl[j * len(bl) // k:(j + 1) * len(bl) // k] for j in range(k)]


def _pareto(front):
    """Houd alleen verzamelingen die niet in een andere bevat zijn; de zwaarste FRONT_MAX."""
    front = sorted(front, key=lambda e: -e[0].bit_count())
    out = []
    for s, st in front:
        if any(s | o == o for o, _ in out):
            continue
        out.append((s, st))
        if len(out) >= FRONT_MAX:
            break
    return out


def groups(cards, gone):
    """Gelijkwaardige kaarten: dezelfde kleur en elke rang ertussen in een eerdere slag gespeeld (gone zonder de
    lopende slag). Hoogste kaart eerst."""
    out = []
    for su in SUITS:
        cs = sorted((c for c in cards if c[0] == su), key=_rk)
        for c in cs:
            g = out[-1] if out and out[-1][0][0] == su else None
            if g is not None and all(su + RANKS[k] in gone for k in range(_rk(g[-1]) + 1, _rk(c))):
                g.append(c); continue
            out.append([c])
    return out


HON7 = 'AKQJT98'
_SUITMOD = None; _HOLD = {}; _HITS = {}


def _suit_modules():
    """suitsolver8, suitlayout8 en sdline uit rdd/_vendor (dezelfde code als in de training)."""
    global _SUITMOD
    if _SUITMOD is None:
        import os, sys
        v = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_vendor')
        if v not in sys.path:
            sys.path.insert(0, v)
        import suitsolver8 as SS, suitlayout8 as SL8, sdline as SLN
        _SUITMOD = (SS, SL8, SLN)
    return _SUITMOD


def _holding(N, S, pool, nE, nW, voidE, voidW):
    """suitsolver8.Holding, maar met de echte resterende kaarten van de verdedigers in plaats van de rest van 13, en
    verdelingen gewogen naar de lege plaatsen (nE, nW kaarten nog in hun hand); een bekende verzaking sluit uit."""
    key = (N, S, pool, nE, nW, voidE, voidW)
    H = _HOLD.get(key)
    if H is not None:
        return H
    SS = _suit_modules()[0]
    H = SS.Holding.__new__(SS.Holding)
    H.N, H.S = N, S; H.Dm, H.Dx = pool; H.d = bin(H.Dm).count('1') + H.Dx
    H.layouts, w = [], []
    sub = SS.hbits(H.Dm); U = nE + nW
    for k in range(len(sub) + 1):
        for comb in itertools.combinations(sub, k):
            em = sum(1 << r for r in comb)
            for ex in range(H.Dx + 1):
                e = k + ex
                if e > nE or H.d - e > nW or (voidE and e) or (voidW and H.d - e):
                    continue
                H.layouts.append(((em, ex), (H.Dm & ~em, H.Dx - ex)))
                w.append(math.comb(H.Dx, ex) * math.comb(U - H.d, nE - e))
    tot = sum(w) or 1
    H.prior = [x / tot for x in w]
    H.index = {lay[0]: j for j, lay in enumerate(H.layouts)}
    if len(_HOLD) > 20000:
        _HOLD.clear(); _HITS.clear()
    _HOLD[key] = H
    return H


def _hits(H, k):
    """Per verdeling de kans dat de single dummy-lijn van de kleur minstens k slagen haalt (suitlayout8.solve)."""
    key = (id(H), k)
    if key not in _HITS:
        SL8 = _suit_modules()[1]
        _HITS[key] = SL8.solve(H, k)[1]
    return _HITS[key]


class OutOfTime(Exception):
    """De tijd voor deze zoekdiepte is op; het resultaat van deze diepte is onvolledig en wordt niet gebruikt."""
    reason = 'tijd'


class OutOfMemory(OutOfTime):
    """De zoektocht werd te groot voor het geheugen (rdd/rengine.py); ook dan telt de vorige volledige diepte."""
    reason = 'geheugen'


class State:
    """Wat iedereen ziet: gespeelde kaarten, de slag, wie aan zet is, slagen van de leider, de twee open handen."""
    __slots__ = ('path', 'leader', 'trick', 'won', 'ntr', 'gone', 'known', 'mover', 'voids')

    def copy(self):
        s = State()
        for k in self.__slots__:
            setattr(s, k, getattr(self, k))
        return s


class Search:
    def __init__(self, worlds, known, declarer, strain, need, state, depth=2, time_limit=None, weights=None, defence=None,
                 leaf=None, cache=None):
        """worlds: lijst van {verdediger: set van resterende kaarten}; known: {leider, dummy: set van resterende kaarten};
        state: State bij de wortel (de leider of dummy aan zet)."""
        self.worlds = worlds; self.n = len(worlds)
        self.dec = declarer; self.side = {declarer, DL.PARTNER[declarer]}
        self.strain = strain; self.need = need; self.depth = depth
        self.root = state; self.root.known = {s: frozenset(v) for s, v in known.items()}
        self.all = (1 << (TOK * self.n)) - 1
        self.leafcache = cache[0] if cache else {}; self.nodes = 0; self.leaves = 0; self.dd_calls = 0; self.mem_peak = 0; self.mem_clears = 0
        self.tt = {}; self.tt_path = {}; self.tt_ctx = {}; self.mismatch = None; self.tt_hits = 0; self.skips = 0; self.cuts = 0; self.dds_fixes = 0; self.dds_exact = 0
        self.deadline = None if time_limit is None else time.time() + time_limit; self.timed_out = False
        self.root_ntr = state.ntr; self.root_dd = None
        self.weights = np.full(self.n, 1.0 / self.n) if weights is None else np.asarray(weights, float) / np.sum(weights)
        self.defence_mode = defence or DEFENCE
        self.keep_all = OPT.get('keep_all', False)
        self.leaf_mode = leaf or LEAF; self.sdcache = cache[1] if cache else {}; self.sd_swaps = 0
        self._prev_motor = cache[2] if cache and len(cache) > 2 else None; self._mot = None

    def motor(self):
        """De Rust-motor (rdd/rengine.py) voor deze zoektocht, of None: dan zoekt de Python-code hieronder."""
        if self._mot is None:
            from . import rengine
            if rengine.lib() is None:
                return None
            self._mot = rengine.Motor(self, self._prev_motor); self._prev_motor = None
        return self._mot

    # ------------------------------------------------------------ toestand
    def advance(self, st, c):
        s = st.copy()
        s.path = st.path + (c,); s.gone = st.gone | {c}; s.trick = st.trick + (c,)
        voids = getattr(st, 'voids', frozenset())
        if st.trick and c[0] != st.trick[0][0] and st.mover not in self.side:   # verdediger bekent niet: openbaar
            voids = voids | {(st.mover, st.trick[0][0])}
        s.voids = voids
        if st.mover in st.known:
            k = dict(st.known); k[st.mover] = st.known[st.mover] - {c}; s.known = k
        if len(s.trick) == 4:
            w = PLAY.trick_winner(list(s.trick), st.leader, self.strain)
            s.won = st.won + (w in self.side); s.ntr = st.ntr + 1; s.leader = w; s.trick = ()
        s.mover = SEATS[(SEATS.index(s.leader) + len(s.trick)) % 4]
        return s

    def legal_known(self, st):
        own = st.known[st.mover]
        if st.trick:
            fol = [c for c in own if c[0] == st.trick[0][0]]
            if fol:
                return fol
        return list(own)

    def hand(self, i, wv):
        return wv.get(i) or self.worlds[i]

    def legal_world(self, st, i, wv):
        own = [c for c in self.hand(i, wv)[st.mover] if c not in st.gone]
        if st.trick:
            fol = [c for c in own if c[0] == st.trick[0][0]]
            if fol:
                return fol
        return own

    def active(self, U):
        return [i for i in range(self.n) if (U >> (TOK * i)) & FULL]

    def remain(self, st, i, wv):
        r = {s: list(st.known[s]) for s in st.known}
        for s, cards in self.hand(i, wv).items():
            r[s] = [c for c in cards if c not in st.gone]
        return r

    def runs(self, st, su):
        """Rijen in een kleur: niet-gespeelde kaarten van de verdedigers zonder open kaart (leider, dummy) ertussen.
        Voor de leider zijn de kaarten van een rij even sterk. Hangt alleen af van wat iedereen ziet."""
        nsk = set().union(*st.known.values()) | set(st.trick)     # een kaart in de lopende slag scheidt ook
        out, cur = {}, []
        for r in RANKS:
            c = su + r
            if c in st.gone and c not in st.trick:
                continue
            if c in nsk:
                if cur: cur = []
                continue
            cur.append(c); out[c] = cur
        return out

    # ------------------------------------------------------------ double dummy aan de bladeren
    def dd_totals(self, st, idx, wv):
        """Slagen van de leider aan het eind, per verdeling in idx, als iedereen vanaf hier double dummy speelt."""
        todo = [i for i in idx if (st.path, i) not in self.leafcache]
        if todo:
            pos = [dict(remain=self.remain(st, i, wv), strain=self.strain, first=st.leader, trick=list(st.trick)) for i in todo]
            res = dds.solve(pos, solutions=1, label='technisch: double dummy')
            self.dd_calls += len(todo); left = 13 - st.ntr
            for i, r in zip(todo, res):
                v = max(r.values())
                self.leafcache[(st.path, i)] = st.won + (v if st.mover in self.side else left - v)
        return {i: self.leafcache[(st.path, i)] for i in idx}

    def leaf(self, st, U, wv):
        self.leaves += 1
        idx = self.active(U); tot = self.dd_totals(st, idx, wv); win = 0
        info = {i: self.sd_world(st, i, wv) for i in idx} if self.leaf_mode == 'sd' else {}
        swap = [i for i in idx if i in info and info[i][1] is not None]
        tot_sw = {}
        if swap:
            pos = []
            for i in swap:
                r = {s_: list(st.known[s_]) for s_ in st.known}; r.update(info[i][1])
                pos.append(dict(remain=r, strain=self.strain, first=st.leader, trick=list(st.trick)))
            left = 13 - st.ntr
            for i, r in zip(swap, dds.solve(pos, solutions=1, label='technisch: kleurlijnen')):
                v = max(r.values()); tot_sw[i] = st.won + (v if st.mover in self.side else left - v)
            self.dd_calls += len(pos)
        for i in idx:
            loc = (U >> (TOK * i)) & FULL
            p, nw, lost = info.get(i, (1.0, None, 0))
            if p >= 0.999 and not lost:
                if tot[i] >= self.need:
                    win |= loc << (TOK * i)
                continue
            v1 = tot_sw.get(i, tot[i]) - lost
            bl = _bits(loc); keep = int(round(p * len(bl)))
            part = (bl[:keep] if tot[i] >= self.need else []) + (bl[keep:] if v1 >= self.need else [])
            win |= sum(1 << q for q in part) << (TOK * i)
        return win

    # ------------------------------------------------------------ zoeken
    def _solve(self, items):
        """items: (st, i, wv) zonder bekende waarden. Lost ze in twee DDS-batches op (leider: alle kaarten,
        verdediger: ook alle kaarten, zodat een ontbrekende kaart opvalt) en zet ze in de cache."""
        for mine in (True, False):
            sel = [(st, i, wv) for st, i, wv in items if (st.mover in self.side) == mine]
            if not sel:
                continue
            last = [(st, i, wv) for st, i, wv in sel if st.ntr == 12]     # laatste slag: zelf uitrekenen
            for st, i, wv in last:
                self.leafcache[(st.path, i, 'v')] = self._last_trick(st, i, wv)
            sel = [x for x in sel if x[0].ntr < 12]
            if not sel:
                continue
            pos = [dict(remain=self.remain(st, i, wv), strain=self.strain, first=st.leader, trick=list(st.trick)) for st, i, wv in sel]
            sol = 3 if mine else 2               # verdediger: alleen zijn double dummy-beste kaarten
            res = dds.solve(pos, solutions=sol, label='technisch: double dummy')
            self.dd_calls += len(sel)
            # DDS laat soms een legale kaart weg (en dds.py bewaart dat in zijn cache): zo'n positie los opnieuw, en een kaart
            # die dan nog ontbreekt exact: speel hem en los de positie daarna op
            for k, ((st, i, wv), r) in enumerate(zip(sel, res)):
                legal = set(self.legal_known(st)) if mine else set()
                if legal - set(r):
                    self.dds_fixes += 1
                    dds._CACHE.pop(dds._key(pos[k], 3), None)
                    r2 = dict(dds.solve([pos[k]], solutions=3, label='technisch: double dummy')[0])
                    left = 13 - st.ntr
                    for c in legal - set(r2):
                        self.dds_exact += 1
                        tot = self._child_total(st, i, wv, c)
                        r2[c] = (tot - st.won) if mine else left - (tot - st.won)     # terug naar slagen van wie aan zet is
                    res[k] = r2
            for (st, i, wv), r in zip(sel, res):
                left = 13 - st.ntr
                self.leafcache[(st.path, i, 'v')] = {c: st.won + (v if mine else left - v) for c, v in r.items()}

    def _child_total(self, st, i, wv, c):
        """Slagen van de leider aan het eind als c nu gespeeld wordt en daarna iedereen double dummy speelt."""
        ch = self.advance(st, c); left = 13 - ch.ntr
        if left == 0 or ch.won >= self.need + 13:
            return ch.won
        if ch.ntr == 12:
            v = self._last_trick(ch, i, wv)
            return max(v.values()) if ch.mover in self.side else min(v.values())
        r = dds.solve([dict(remain=self.remain(ch, i, wv), strain=self.strain, first=ch.leader, trick=list(ch.trick))],
                      solutions=1, label='technisch: double dummy')[0]
        v = max(r.values())
        return ch.won + (v if ch.mover in self.side else left - v)

    def _last_trick(self, st, i, wv):
        """De laatste slag: iedereen heeft nog hoogstens een kaart."""
        rem = self.remain(st, i, wv); out = {}
        for c in rem[st.mover]:
            trick = list(st.trick) + [c]; seat = st.mover
            while len(trick) < 4:
                seat = SEATS[(SEATS.index(seat) + 1) % 4]; trick.append(rem[seat][0])
            w = PLAY.trick_winner(trick, st.leader, self.strain)
            out[c] = st.won + (w in self.side)
        return out

    def card_values(self, st, idx, wv, M=1, U=None):
        """Per verdeling in idx: {kaart: slagen van de leider aan het eind} voor de legale kaarten van wie aan zet is
        (bij een verdediger alleen zijn beste), als daarna iedereen double dummy speelt."""
        if any((st.path, i, 'v') not in self.leafcache for i in idx):
            self.prefetch(st, wv, idx, M, U)
            todo = [(st, i, wv) for i in idx if (st.path, i, 'v') not in self.leafcache]
            if todo:
                self._solve(todo)
        return {i: self.leafcache[(st.path, i, 'v')] for i in idx}

    def prefetch(self, st, wv, idx, M, U=None, levels=None, cap=None):
        """Reken de posities van de komende kaarten vooruit uit, laag voor laag, zodat DDS grote batches krijgt.
        Volgt dezelfde vertakking als search (children()), zonder te letten op de zoekdiepte."""
        levels = levels or PREFETCH_LEVELS; cap = cap or PREFETCH_CAP
        if U is None:
            U = 0
            for i in idx:
                U |= FULL << (TOK * i)
        frontier = [(st, U, wv, M)]
        for _ in range(levels):
            need = [(s_, i, wv_) for s_, U_, wv_, _m in frontier for i in self.active(U_) if (s_.path, i, 'v') not in self.leafcache]
            if need:
                self._solve(need)
            nxt = []
            for s_, U_, wv_, m_ in frontier:
                if s_.won >= self.need or s_.won + 13 - s_.ntr < self.need or len(self.active(U_)) <= 1:
                    continue
                ch = self.children(s_, U_, wv_)
                if s_.mover in self.side:
                    m_ = m_ - 1 if len(ch) > 1 else m_
                    if m_ <= 0:
                        continue                    # daar stopt search ook: de waarden van deze knoop zijn genoeg
                nxt += [(self.advance(s_, c), U2, w2, m_) for c, U2, w2 in ch]
            frontier = nxt
            if not frontier or sum(len(self.active(u)) for _, u, _, _m in frontier) > cap:
                break

    def children(self, st, U, wv):
        """De kaarten die in deze knoop gespeeld worden, met de stukjes en verdelingen die erbij horen (waarden in de cache)."""
        idx = self.active(U); vals = {i: self.leafcache[(st.path, i, 'v')] for i in idx}
        if st.mover in self.side:
            return [(c, U, wv) for w, c in self.kept(st, U, idx, vals)]
        branch, wvb = self.defence(st, U, idx, vals, wv)
        out = []
        for c in sorted(branch, key=lambda c: (SUITS.index(c[0]), _rk(c))):
            wv2 = wv
            if c in wvb:
                wv2 = dict(wv); wv2.update(wvb[c])
            out.append((c, branch[c], wv2))
        return out

    def kept(self, st, U, idx, vals):
        """Kaarten van de leider (een per groep gelijkwaardige kaarten) met hun double dummy-winst. Gewone zoektocht: kaarten
        die double dummy nergens beter zijn dan een andere vallen af (bij gelijk blijft de eerste); dat houdt de diepte op
        echte keuzes. Met keep_all (Uitspelen) vallen alleen kaarten af die nergens double dummy maken: double dummy-
        dominantie zegt niets over single dummy (3SA van 15-12-2026: ♣2 naar ♣H, de combinatielijn, viel zo weg)."""
        cls = groups(self.legal_known(st), st.gone - set(st.trick))
        wins = []
        for g in cls:
            w = 0
            for i in idx:
                if vals[i][g[0]] >= self.need:
                    w |= U & (FULL << (TOK * i))
            wins.append((w, g[0]))
        if self.keep_all:
            return [(w, c) for w, c in sorted(wins, key=lambda e: -e[0].bit_count()) if w]
        kept = []                                   # gewone zoektocht: double dummy-gedomineerde kaarten vallen af
        for w, c in sorted(wins, key=lambda e: -e[0].bit_count()):
            if not any(w | k == k for k, _ in kept):
                kept.append((w, c))
        return kept

    # ------------------------------------------------------------ blad: single dummy-lijn per kleur
    def sd_world(self, st, i, wv):
        """Per verdeling aan een blad: (p, hand van O en W na ruilen of None, slagen minder). p is de kans dat de leider
        met de single dummy-lijn per kleur (suitsolver8, met de resterende kaarten) in deze verdeling overal zijn double
        dummy-slagen haalt; mist een lijn, dan ruilen O en W kaarten in die kleur tot de kleur double dummy oplevert wat de
        lijn haalt (zoals sdline.py). Wat de leider in deze knoop al weet: de lengtes van O en W, en wie heeft afgegooid."""
        key = (st.path, i)
        if key in self.sdcache:
            return self.sdcache[key]
        SS, SL8, SLN = _suit_modules()
        rem = self.remain(st, i, wv); dec = self.dec; dum = DL.PARTNER[dec]; E = DL.LHO[dec]; W = DL.LHO[dum]
        nE, nW = len(rem[E]), len(rem[W]); voids = getattr(st, 'voids', frozenset())
        p_all, new, lost = 1.0, {E: list(rem[E]), W: list(rem[W])}, 0
        for su in SUITS:
            Nc = [c for c in rem[dec] if c[0] == su]; Sc = [c for c in rem[dum] if c[0] == su]
            Ec = [c for c in rem[E] if c[0] == su]; Wc = [c for c in rem[W] if c[0] == su]
            if not (Nc or Sc) or not (Ec or Wc):
                continue
            order = sorted(Nc + Sc + Ec + Wc, key=_rk)
            rk = {c: (j if j < 7 else SS.X) for j, c in enumerate(order)}

            def rp(cs):
                return (sum(1 << rk[c] for c in cs if rk[c] < 7), sum(1 for c in cs if rk[c] == SS.X))
            rN, rS, rE, rW = rp(Nc), rp(Sc), rp(Ec), rp(Wc)
            pool = (rE[0] | rW[0], rE[1] + rW[1])
            H = _holding(rN, rS, pool, nE, nW, (E, su) in voids, (W, su) in voids)
            li = H.index.get(rE)
            if li is None:
                continue
            d = SS.dd(H.hands(li), (), -1)
            if d <= 0:
                continue
            h0 = _hits(H, d)[li]
            if h0 > 0.99:
                continue
            h1 = _hits(H, d - 1)[li] if d >= 2 else 1.0
            p_all *= h0
            target = d - 1 if h1 >= 0.5 else d - 2
            sw = SLN.suit_swap(rN, rS, rE, rW, target)
            if sw is None:
                lost += d - target
                continue
            hon = {j: c for c, j in rk.items() if j < 7}
            e, w = [c for c in new[E] if c[0] == su], [c for c in new[W] if c[0] == su]
            for ce, cw in sw:
                re_ = min((c for c in e if rk[c] == SS.X), key=lambda c: -_rk(c), default=None) if ce == 'x' else hon[HON7.index(ce)]
                rw = min((c for c in w if rk[c] == SS.X), key=lambda c: -_rk(c), default=None) if cw == 'x' else hon[HON7.index(cw)]
                if re_ is None or rw is None or re_ not in e or rw not in w:
                    lost += d - target; break
                e.remove(re_); w.remove(rw); e.append(rw); w.append(re_)
            else:
                new[E] = [c for c in new[E] if c[0] != su] + e; new[W] = [c for c in new[W] if c[0] != su] + w
                self.sd_swaps += 1
        changed = new[E] != rem[E] or new[W] != rem[W]
        out = (p_all, new if changed else None, lost)
        self.sdcache[key] = out
        return out

    def sd_kept(self, st, U, idx, wv, kept):
        """Winst per kaart aan een blad, met de single dummy-lijnen per kleur: van de stukjes van een verdeling krijgt
        het deel p de gewone double dummy-uitkomst, de rest de uitkomst na de ruil (en min de slagen die niet te ruilen waren)."""
        info = {i: self.sd_world(st, i, wv) for i in idx}
        swap = [i for i in idx if info[i][1] is not None and (st.path, i, 'sw') not in self.leafcache]
        if swap:
            pos = []
            for i in swap:
                r = {s: list(st.known[s]) for s in st.known}; r.update(info[i][1])
                pos.append(dict(remain=r, strain=self.strain, first=st.leader, trick=list(st.trick)))
            res = dds.solve(pos, solutions=3, label='technisch: kleurlijnen'); self.dd_calls += len(pos)
            left = 13 - st.ntr; mine = st.mover in self.side
            for i, r in zip(swap, res):
                self.leafcache[(st.path, i, 'sw')] = {c: st.won + (v if mine else left - v) for c, v in r.items()}
        vals = {i: self.leafcache[(st.path, i, 'v')] for i in idx}
        out = []
        for w0, c in kept:
            w = 0
            for i in idx:
                loc = (U >> (TOK * i)) & FULL
                if not loc:
                    continue
                p, nw, lost = info[i]
                v0 = vals[i].get(c, -99)
                if p >= 0.999 and not lost:
                    if v0 >= self.need:
                        w |= loc << (TOK * i)
                    continue
                v1 = (self.leafcache[(st.path, i, 'sw')].get(c, -99) if nw is not None else v0) - lost
                bl = _bits(loc); keep = int(round(p * len(bl)))
                part = (bl[:keep] if v0 >= self.need else []) + (bl[keep:] if v1 >= self.need else [])
                w |= sum(1 << q for q in part) << (TOK * i)
            out.append((w, c))
        return out

    def defence(self, st, U, idx, vals, wv):
        # verdediger aan zet, double dummy: hij speelt een kaart die in die verdeling voor de verdediging het beste is.
        # Zijn er meer even goede, dan kiest hij willekeurig (de stukjes van de verdeling worden verdeeld): zo leest de
        # leider niets uit een vaste voorkeur. Binnen een rij (even sterk tegen de open kaarten):
        #  * honneurs in een korte rij (hoogstens RC_RUN kaarten, zoals VB of HVB): elke kaart apart (restricted choice)
        #  * anders de laagste kaart van de rij, ook in een lange rij met honneurs (VB1098) of een kleur zonder open
        #    kaarten: welke kaart hij daaruit speelt zegt de leider niets, en bij weinig verdelingen zou de leider er
        #    anders toevallig uit afleiden in welke verdeling hij zit; heeft zijn partner die, dan wisselen ze binnen de rij, zodat de leider
        #    aan de kaart niet ziet welke kleintjes de verdediger heeft (geen spot-card fingerprinting)
        branch = {}; wvb = {}
        runs_by_suit = {}
        partner = DL.PARTNER[st.mover]
        for i in idx:
            loc = (U >> (TOK * i)) & FULL; base = TOK * i
            v = vals[i]; best = min(v.values()); h = self.hand(i, wv)
            legal = self.legal_world(st, i, wv)
            if self.defence_mode != 'adv_all':
                legal = [c for c in legal if v.get(c, 99) == best]
            opts = []; seen_run = set()               # per rij een groep: [(kaart, aangepaste verdeling of None)]
            for c0 in sorted(legal, key=lambda c: (SUITS.index(c[0]), _rk(c))):
                su = c0[0]
                rs = runs_by_suit.get(su) or runs_by_suit.setdefault(su, self.runs(st, su))
                run = rs[c0]
                if id(run) in seen_run:
                    continue
                seen_run.add(id(run))
                g = sorted((c for c in legal if c in run), key=_rk)
                if len(g) > 1 and any(c[1] in HON for c in g) and len(run) <= RC_RUN:
                    opts.append([(c, None) for c in g])
                elif len(g) == 1 and g[0][1] in HON and len(run) <= RC_RUN:
                    opts.append([(g[0], None)])
                else:
                    c = run[-1]                         # laagste kaart van de rij
                    if c in h[st.mover]:
                        opts.append([(c, None)])
                    else:                               # zijn partner heeft hem: wissel met zijn laagste
                        mine = g[-1]
                        h2 = dict(h); h2[st.mover] = (h[st.mover] - {mine}) | {c}; h2[partner] = (h[partner] - {c}) | {mine}
                        opts.append([(c, h2)])
            # dichtbij (de eerste ADV_TRICKS slagen): de verdediger kiest de rij die het slechtst is voor de leider (elke
            # rij krijgt alle stukjes); verder weg kiest hij een rij willekeurig (de stukjes worden verdeeld)
            adversarial = self.defence_mode != 'random' or st.ntr < self.root_ntr + ADV_TRICKS
            parts = [(grp, loc) for grp in opts] if adversarial else \
                [(grp, sum(1 << q for q in p_)) for grp, p_ in zip(opts, _split(_bits(loc), len(opts)))]
            for grp, l2 in parts:
                for (c, h2), p_ in zip(grp, _split(_bits(l2), len(grp))):
                    if not p_:
                        continue
                    branch[c] = branch.get(c, 0) | (sum(1 << q for q in p_) << base)
                    if h2 is not None:
                        wvb.setdefault(c, {})[i] = h2
        return branch, wvb

    def _wvsig(self, U, wv):
        if not wv:
            return None
        return frozenset((i, tuple(sorted(h.items()))) for i, h in wv.items() if (U >> (TOK * i)) & FULL)

    def search(self, st, U, M, wv, alpha=()):
        """Pareto-front van (verzameling gewonnen stukjes, strategie) in deze knoop. wv: verdelingen die op dit pad zijn
        aangepast (kleine kaarten binnen een rij gewisseld), per index. alpha: verzamelingen die de leider in de knoop
        erboven al haalt; een verdedigersknoop die daar niet bovenuit kan komen, mag stoppen (zijn front telt dan niet).
        Transpositietabel: wat de leider weet is precies U (de verdelingen die passen bij wat hij zag), dus de deelopgave
        ligt vast door de gespeelde kaarten, de lopende slag, U, de aangepaste verdelingen en M."""
        key = (st.gone, st.trick, st.leader, st.won, getattr(st, 'voids', None), M, U, self._wvsig(U, wv))
        hit = self.tt.get(key) if OPT['tt'] else None
        if hit is not None:
            self.tt_hits += 1
            if OPT.get('verify') and self.tt_hits <= OPT['verify']:
                OPT['tt'] = False
                try:
                    fresh, _ = self._search(st, U, M, wv, ())
                finally:
                    OPT['tt'] = True
                if {x for x, _ in fresh} != {x for x, _ in hit}:
                    self.mismatch = (self.tt_ctx.get(key), (st, U, M, wv))
                    raise RuntimeError(f'TT-VERSCHIL {st.path} eerder {self.tt_path.get(key)} M={M} mover={st.mover} '
                                       f'tt={sorted(x.bit_count() for x, _ in hit)[-3:]} vers={sorted(x.bit_count() for x, _ in fresh)[-3:]}')
            return hit
        front, exact = self._search(st, U, M, wv, alpha)
        if exact:
            if len(self.tt) > TT_MAX:
                self.tt.clear()
            self.tt[key] = front
            if OPT.get('verify'):
                self.tt_path[key] = st.path; self.tt_ctx[key] = (st, U, M, wv)
        return front

    def _search(self, st, U, M, wv, alpha):
        """(front, exact): exact False als een verdedigersknoop eerder stopte omdat alpha alles al overtrof."""
        self.nodes += 1
        if U == 0:
            return [(0, ('leeg',))], True
        left = 13 - st.ntr
        if st.won >= self.need:
            return [(U, ('gemaakt',))], True
        if st.won + left < self.need:
            return [(0, ('down',))], True
        if self.deadline is not None and time.time() > self.deadline:
            raise OutOfTime()                   # nooit half double dummy: de aanroeper houdt de vorige volledige diepte
        if self.nodes % 64 == 0:
            progress.check()                    # Stop in de app
        if M <= 0:
            return [(self.leaf(st, U, wv), ('dd',))], True
        idx = self.active(U)
        if len(idx) == 1:                       # nog maar een verdeling past bij wat de leider zag: hij kent haar
            v = self.card_values(st, idx, wv, 0, U)[idx[0]]
            tot = max(v.values()) if st.mover in self.side else min(v.values())
            return [(U if tot >= self.need else 0, ('dd',))], True
        vals = self.card_values(st, idx, wv, M, U)
        if st.mover in self.side:
            kept = self.kept(st, U, idx, vals)
            m2 = M - 1 if len(kept) > 1 else M
            k = len(kept)
            if m2 <= 0:
                if self.leaf_mode == 'sd':
                    kept = self.sd_kept(st, U, idx, wv, kept)
                return _pareto([(w, ('speel', c, ('dd',), k)) for w, c in kept]), True
            front = []
            for w, c in kept:
                if OPT['skip'] and any(w & ~s == 0 for s, _ in front):     # zelfs double dummy niet meer dan al gehaald: kan niets toevoegen
                    self.skips += 1
                    continue
                for s, sub in self.search(self.advance(st, c), U, m2, wv, alpha=tuple(x for x, _ in front)):
                    front.append((s, ('speel', c, sub, k)))
                front = _pareto(front)
                if front and front[0][0] == U:
                    return front[:1], True
            return front, True
        branch, wvb = self.defence(st, U, idx, vals, wv)
        front = [(U, {})]
        for c in sorted(branch, key=lambda c: (SUITS.index(c[0]), _rk(c))):
            T = branch[c]; rest = U & ~T
            wv2 = wv
            if c in wvb:
                wv2 = dict(wv); wv2.update(wvb[c])
            sub = self.search(self.advance(st, c), T, M, wv2)
            new = []
            for s, d in front:
                for s2, st2 in sub:
                    nd = dict(d); nd[c] = st2
                    new.append((s & (s2 | rest), nd))
            front = _pareto(new)
            if all(s == 0 for s, _ in front):           # niets meer te winnen: verdere kaarten maken het niet beter
                self.cuts += 1
                return [(0, ('verdediging', front[0][1]))], True
            if OPT['alpha'] and alpha and all(any(s & ~a == 0 for a in alpha) for s, _ in front):
                self.cuts += 1                          # de leider haalt elders al meer: deze knoop telt niet
                return [(s, ('verdediging', d)) for s, d in front], False
        return [(s, ('verdediging', d)) for s, d in front], True

    def share(self, tokens):
        """Gewogen aandeel van een verzameling stukjes: per verdeling haar gewicht maal het deel van haar stukjes."""
        return float(sum(self.weights[i] * ((tokens >> (TOK * i)) & FULL).bit_count() for i in range(self.n)) / TOK)

    def _mark_timeout(self):
        self.timed_out = True
        return False

    # ------------------------------------------------------------ wortel
    def world_frac(self, tokens):
        """Per verdeling het deel van haar stukjes in een verzameling (0..1)."""
        return np.array([((tokens >> (TOK * i)) & FULL).bit_count() / TOK for i in range(self.n)])

    def run(self, depth=None, deadline=None, label='', order=None, eta=None):
        """Per kaart (groep gelijkwaardige kaarten) van wie aan zet is de beste lijn tot deze diepte. De kaarten gaan op
        volgorde van hun DD-gemiddelde; een kaart waarvan het DD-gemiddelde niet boven de beste technische kans tot nu toe
        uitkomt, kan niet beter worden (technisch is nooit meer dan double dummy) en wordt niet doorzocht: p_tech None,
        p_tech_max zijn DD-gemiddelde. deadline: tijdstip waarop OutOfTime volgt (deze diepte telt dan niet).
        order: {kaart: kans} van een vorige diepte; de kansrijkste kaarten gaan dan eerst, zodat de DD-grens eerder snoeit."""
        depth = depth or self.depth; self.deadline = deadline
        st = self.root; U = self.all
        if st.mover not in self.side:
            raise DL.InputError('technisch afspelen rekent voor de leider: de leider of de dummy moet aan zet zijn')
        cls = groups(self.legal_known(st), st.gone - set(st.trick))
        m2 = depth - 1 if len(cls) > 1 else depth
        if self.root_dd is None:                # double dummy per kaart en per verdeling (DD-kolom en bovengrens)
            pos = [dict(remain=self.remain(st, i, {}), strain=self.strain, first=st.leader, trick=list(st.trick)) for i in range(self.n)]
            res = dds.solve(pos, solutions=3, label='technisch: double dummy nu'); left = 13 - st.ntr
            self.root_dd = {g[0]: np.array([st.won + r[g[0]] for r in res]) for g in cls}
        info = []
        for g in cls:
            dd = self.root_dd[g[0]]
            info.append((g, dd, float(self.weights @ (dd >= self.need))))
        if order:
            info.sort(key=lambda x: (-order.get(x[0][0], -1.0), -x[2]))
        else:
            info.sort(key=lambda x: -x[2])
        out = []; best_p = -1.0
        for k, (g, dd, ddm) in enumerate(info):
            if eta and label.endswith(')'):      # resttijd, naar het aandeel kaarten dat nog moet
                progress.report(f'technisch afspelen{label[:-1]}, nog ongeveer {_dur(eta * (1 - k / len(info)))})', k, len(info))
            else:
                progress.report(f'technisch afspelen{label}', k, len(info))
            row = dict(card=g[0], cards=g, dd_make=ddm, e_dd=float(self.weights @ dd), dd_win=(dd >= self.need).astype(float))
            if ddm <= best_p + 1e-12:
                row.update(p_tech=None, p_tech_max=ddm, strategy=('speel', g[0], ('dd',), len(cls)), won_set=None)
            else:
                mot = self.motor()
                if mot is not None:             # Rust: dezelfde fronten en strategieën, sneller
                    sets = mot.search(g[0], m2, -1.0 if self.deadline is None else max(0.0, self.deadline - time.time()))
                    j = max(range(len(sets)), key=lambda q: self.share(sets[q]))
                    best_s, best = sets[j], mot.strategy(j)
                    for k_, v_ in mot.stats().items():
                        setattr(self, k_, v_)
                else:
                    front = self.search(self.advance(st, g[0]), U, m2, {})
                    best_s, best = max(front, key=lambda e: self.share(e[0]))
                p = self.share(best_s); best_p = max(best_p, p)
                row.update(p_tech=p, p_tech_max=p, strategy=('speel', g[0], best, len(cls)), won_set=best_s)
            out.append(row)
        progress.report(f'technisch afspelen{label}', len(info), len(info))
        out.sort(key=lambda r: (r['p_tech'] is None, -(r['p_tech'] if r['p_tech'] is not None else r['p_tech_max']), -r['dd_make']))
        return out

    def tree(self, strategy, max_nodes=1500):
        """De lijn als boom voor de pagina: {'s': hand, 'c': kaart, 'k': aantal keuzes, 'n': vervolg} voor de leider,
        {'s': hand, 'b': [{'c': [kaarten], 'n': vervolg}]} voor een tegenspeler (kaarten met hetzelfde vervolg samen),
        {'e': 'dd' | 'gemaakt' | 'down'} aan het eind; {'e': 'meer'} als de boom te groot wordt."""
        count = [0]

        def walk(st, node):
            count[0] += 1
            if count[0] > max_nodes:
                return {'e': 'meer'}
            kind = node[0]
            if kind == 'speel':
                return {'s': st.mover, 'c': node[1], 'k': node[3] if len(node) > 3 else 1, 'n': walk(self.advance(st, node[1]), node[2])}
            if kind == 'verdediging':
                br = {}
                led = st.trick[0][0] if st.trick else None
                for c in sorted(node[1], key=lambda c: (SUITS.index(c[0]), _rk(c))):
                    sub = walk(self.advance(st, c), node[1][c])
                    how = '' if led is None or c[0] == led else ('troeft' if c[0] == self.strain else 'gooit af')
                    key = json.dumps([how, sub], sort_keys=True)
                    br.setdefault(key, [[], sub, how])[0].append(c)
                return {'s': st.mover, 'b': [dict({'c': cs, 'n': sub}, **({'h': how} if how else {})) for cs, sub, how in br.values()]}
            return {'e': {'gemaakt': 'gemaakt', 'down': 'down'}.get(kind, 'dd')}
        return walk(self.root, strategy)


# ------------------------------------------------------------------ lijn in woorden
SYM = {'S': '♠', 'H': '♥', 'D': '♦', 'C': '♣'}


def card_txt(c):
    return SYM[c[0]] + ('10' if c[1] == 'T' else c[1])


def describe(strat, limit=4):
    """De lijn kort: de eerste kaart, en per reactie van de verdediging de volgende echte keuze van de leider."""
    if strat[0] != 'speel':
        return ''
    first = card_txt(strat[1]); nxt = {}

    def walk(s, after):
        if s[0] == 'speel':
            return s[1], s[2]
        if s[0] == 'verdediging':
            return None, s
        return None, None
    _, sub = walk(strat, None)
    if sub is None or sub[0] != 'verdediging':
        return first
    # loop door gedwongen kaarten tot de volgende verdediging of keuze
    for d, s in sub[1].items():
        node = s; seq = []
        while node and node[0] == 'speel':
            seq.append(node[1]); node = node[2]
            if node and node[0] == 'verdediging' and len(node[1]) == 1:
                (d2, node), = node[1].items()
        if seq:
            nxt.setdefault(card_txt(seq[0]), []).append(card_txt(d))
    if not nxt or len(nxt) == 1:
        return first + (f' → {next(iter(nxt))}' if nxt else '')
    parts = [f"{p} na {'/'.join(ds[:limit])}{'…' if len(ds) > limit else ''}" for p, ds in nxt.items()]
    return first + ' → ' + '; '.join(parts)


# ------------------------------------------------------------------ vanuit de app
def setup(known_hands, contract, declarer, played, constraints=None, n=200, seed=0, world_filter=None, max_tries=2_000_000):
    """Lees de situatie zoals de app haar kent en schud de verborgen handen. Geeft (st, known, worlds, info).
    known_hands {seat: 'S.H.D.C'}: alleen de leider en de dummy tellen; played: gespeelde kaarten (minstens de uitkomst).
    world_filter: optioneel f(hands {seat: set van 13 kaarten}) -> bool, extra eis op de hele verdeling (voor tests)."""
    hands = {DL.parse_seat(k, 'hand'): DL.norm_hand(v) for k, v in (known_hands or {}).items() if v}
    level, strain, dbl = DL.parse_contract(contract); dec = DL.parse_seat(declarer); dummy = DL.PARTNER[dec]
    played = [DL.norm_card(c) for c in (played or [])]
    if not played:
        raise DL.InputError('technisch afspelen begint na de uitkomst: geef eerst de uitkomst')
    for s in (dec, dummy):
        if s not in hands:
            raise DL.InputError('technisch afspelen heeft de hand van de leider en van de dummy nodig')
    open_hands = {s: hands[s] for s in (dec, dummy)}
    rs = PLAY.replay(open_hands, dec, strain, played)
    if rs['done']:
        raise DL.InputError('het spel is uit')
    if rs['mover'] not in (dec, dummy):
        raise DL.InputError('technisch afspelen rekent de beslissingen van de leider: speel eerst de kaart van de tegenspeler')
    hidden = [s for s in SEATS if s not in (dec, dummy)]
    fixed = {s: (DL.hand_cards(open_hands[s]) if s in open_hands else list(rs['played_by'][s])) for s in SEATS}
    specs, pairs = PLAY.CON.parse_deal_spec(constraints)
    cons = {'seats': {s: v for s, v in specs.items() if s in hidden}, 'pairs': pairs}
    rng = np.random.default_rng(seed); worlds = []; tried = 0
    for _ in range(50):
        got, t = PLAY.sample(fixed, cons, {s: rs['voids'][s] for s in hidden}, max(n - len(worlds), 50), rng, max_tries)
        tried += t
        for d in got:
            full = {s: set(DL.hand_cards(d[s])) for s in SEATS}
            if world_filter is None or world_filter(full):
                worlds.append({s: frozenset(full[s]) for s in hidden})
        if len(worlds) >= n or world_filter is None or not got:
            break
    worlds = worlds[:n]
    if not worlds:
        raise DL.InputError('geen verdeling past bij de eisen en het spel tot nu toe')
    st = State(); st.path = (); st.leader = rs['leader']; st.trick = tuple(rs['trick']); st.ntr = len(rs['tricks'])
    st.won = rs['won']['decl']; st.gone = frozenset(played); st.mover = rs['mover']
    st.voids = frozenset((s, su) for s in hidden for su in rs['voids'][s])
    known = {s: set(rs['remain'][s]) for s in (dec, dummy)}
    info = dict(declarer=dec, dummy=dummy, strain=strain, level=level, need=level + 6, dbl=dbl, played=played,
                full={s: DL.hand_cards(open_hands[s]) for s in (dec, dummy)}, constraints=constraints,
                mover=rs['mover'], hidden=hidden, tried=int(tried), won=st.won, tricks_done=st.ntr)
    return st, known, worlds, info



# ------------------------------------------------------------------ realistische kans
P_MIN = 0.01                   # kaarten van een verdediger met minder kans dan dit vallen af (de rest wordt herschaald)


class Realistic:
    """Dezelfde lijnen tegen verdedigers zoals het model per kaart (Vkaart) ze kent: per verdeling de kans op elke kaart
    die een verdediger in vugraph speelde in die positie, en aan het eind van een lijn de maakkans van Vkaart."""

    def __init__(self, worlds, info, vul='none', scoring='IMPs', auction=None, dealer=None):
        import torch
        from . import options as O, fastplay as FP
        self.torch = torch; self.info = info
        self.R = R = O._rdd_play(); self.net, lab = O.load()
        dec, dummy, strain = info['declarer'], info['dummy'], info['strain']
        self.dec = dec; self.side = {dec, dummy}; self.strain = strain; self.need = info['need']
        self.trump = strain if strain in SUITS else None
        self.rel = {dec: 0, DL.LHO[dec]: 1, dummy: 2, DL.LHO[dummy]: 3}
        self.lay = [{s: (list(info['full'][s]) if s in self.side else sorted(w[s])) for s in SEATS} for w in worlds]
        simple, _ = O._split_constraints(info.get('constraints'), info['hidden'])
        self.spec = dict(hands={s: '' for s in SEATS}, declarer=dec,
                         contract=f"{info['level']}{strain}", dbl=info['dbl'], vul=vul or 'none', scoring=scoring or 'IMPs',
                         dealer=(dealer or 'N') if auction else 'N', auction=DL.norm_auction(auction) if auction else None,
                         played=list(info['played']), constraints=simple)
        for s in self.side:
            self.spec['hands'][s] = '.'.join(''.join(r for r in RANKS if su + r in info['full'][s]) for su in SUITS)
        self.scoring = scoring
        with O._run_lock:
            orig = R.static_features
            if O._loaded and O._loaded[1] is not None:
                from . import vkaart as VK
                ext = None
                if self.spec.get('auction'):
                    from .api import _auction_cons
                    ext = _auction_cons(self.spec['auction'], self.spec.get('dealer'))
                R.static_features = VK.static_features(orig, self.spec.get('constraints'), ext)
            try:
                progress.report('realistisch: kenmerken', None, None)
                df = FP.board_rows(R, self.lay, self.spec, strain)
                self.S, self.C, AC, AS, self.own = R.static_features(df, lab)
            finally:
                R.static_features = orig
        self.AC = torch.from_numpy(AC.astype(np.int64)); self.AS = torch.from_numpy(AS.astype(np.int64))
        self.w = self._weights()

    # -------------------------------------------------------------- hulp
    def _state(self, hist):
        seats, winners, mover = self.R.history_seats(list(hist), DL.LHO[self.dec], self.trump)
        won = sum(x in self.side for x in winners)
        k0 = len(hist) // 4 * 4
        return dict(mover=mover, won=won, ntr=len(winners), trick=list(hist[k0:]),
                    first=seats[k0] if len(hist) % 4 else mover)

    def _remain(self, i, hist):
        gone = set(hist)
        return {s: [c for c in self.lay[i][s] if c not in gone] for s in SEATS}

    def _legal(self, i, hist, mover):
        st = self._state(hist); own = [c for c in self.lay[i][mover] if c not in set(hist)]
        if st['trick']:
            fol = [c for c in own if c[0] == st['trick'][0][0]]
            if fol:
                return fol
        return own

    def _dd(self, items):
        """items: (i, hist). Slagen van de leider aan het eind als vanaf hier iedereen double dummy speelt."""
        pos = []; meta = []
        for i, hist in items:
            st = self._state(hist)
            pos.append(dict(remain=self._remain(i, hist), strain=self.strain, first=st['first'], trick=st['trick'])); meta.append(st)
        res = dds.solve(pos, solutions=1, label='realistisch: double dummy') if pos else []
        out = []
        for st, r in zip(meta, res):
            v = max(r.values()); left = 13 - st['ntr']
            out.append(st['won'] + (v if st['mover'] in self.side else left - v))
        return out

    def _net(self, idx, hist, dd):
        st = self._state(hist); idx = np.asarray(idx)
        xs, xc = self.R.state_inputs(self.S[idx], self.C[idx], self.own[idx], list(hist), np.asarray(dd, float), self.need,
                                     st['won'], self.rel[st['mover']])
        with self.torch.no_grad():
            if self.net.auction:
                res, pol = self.net(xs, xc, self.AC[idx], self.AS[idx])
            else:
                res, pol = self.net(xs, xc)
        return res, pol

    def _weights(self):
        """Gewicht per verdeling: de kans dat de verborgen spelers de kaarten kozen die ze speelden (zoals fastplay)."""
        played = list(self.info['played']); hidden = set(self.info['hidden'])
        logw = np.zeros(len(self.lay)); Fn = self.torch.nn.functional
        seats, _, _ = self.R.history_seats(played, DL.LHO[self.dec], self.trump)
        for q in range(len(played)):
            if seats[q] not in hidden:
                continue
            sub = tuple(played[:q]); st = self._state(sub)
            rows = [i for i in range(len(self.lay)) if len(self._legal(i, sub, st['mover'])) > 1]
            if not rows:
                continue
            dd = self._dd([(i, sub) for i in rows])
            _, pol = self._net(rows, sub, dd)
            legal = np.zeros((len(rows), 52), bool)
            for r, i in enumerate(rows):
                legal[r, [self.R.CI[c] for c in self._legal(i, sub, st['mover'])]] = True
            pr = Fn.softmax(pol.masked_fill(~self.torch.from_numpy(legal), -1e9), -1).numpy()[:, self.R.CI[played[q]]]
            logw[rows] += np.log(np.clip(pr, 1e-6, 1))
        w = np.exp(logw - logw.max())
        return w / w.sum()

    def _key(self, a, hist, dct):
        """De tak van de technische lijn voor kaart a: dezelfde kaart, of een kaart uit dezelfde rij (even sterk tegen de
        open kaarten). None: een kaart die de technische verdediging nooit speelt (een fout van de verdediging)."""
        if a in dct:
            return a
        gone = set(hist); st = self._state(hist)
        open_ = {c for s in self.side for c in self.info['full'][s] if c not in gone} | set(st['trick'])
        run, cur = {}, []
        for r in RANKS:
            c = a[0] + r
            if c in gone and c not in st['trick']:
                continue
            if c in open_:
                cur = []; continue
            cur.append(c); run[c] = cur
        same = run.get(a, [])
        for k in dct:
            if k in same:
                return k
        return None

    # -------------------------------------------------------------- evaluatie
    def evaluate(self, strategy, max_groups=4000):
        """Realistische maakkans van een lijn (strategieboom uit Search), gewogen over de verdelingen."""
        Fn = self.torch.nn.functional
        root = tuple(self.info['played'])
        value = np.zeros(len(self.lay))
        queue = {root: (strategy, {i: 1.0 for i in range(len(self.lay))})}
        leaves = {}                                          # hist -> {i: massa}
        groups_done = 0
        while queue:
            hist = min(queue, key=len); strat, items = queue.pop(hist); groups_done += 1
            kind = strat[0]
            if kind == 'gemaakt' or kind == 'down':
                v = 1.0 if kind == 'gemaakt' else 0.0
                for i, m in items.items():
                    value[i] += m * v
                continue
            if kind == 'speel' and (len(strat) < 4 or strat[3] > 1 or len(hist) == len(root)) and groups_done < max_groups:
                c = strat[1]
                if c in self._legal(0, hist, self._state(hist)['mover']):      # open handen: in elke verdeling gelijk
                    self._push(queue, hist + (c,), strat[2], items)
                    continue
            if kind == 'verdediging' and groups_done < max_groups:
                idx = sorted(items); st = self._state(hist)
                dd = self._dd([(i, hist) for i in idx])
                _, pol = self._net(idx, hist, dd)
                legal = np.zeros((len(idx), 52), bool); lists = []
                for r, i in enumerate(idx):
                    L = self._legal(i, hist, st['mover']); lists.append(L)
                    legal[r, [self.R.CI[c] for c in L]] = True
                pr = Fn.softmax(pol.masked_fill(~self.torch.from_numpy(legal), -1e9), -1).numpy()
                for r, i in enumerate(idx):
                    ps = {c: pr[r, self.R.CI[c]] for c in lists[r]}
                    keep = {c: p for c, p in ps.items() if p >= P_MIN} or {max(ps, key=ps.get): 1.0}
                    tot = sum(keep.values())
                    for c, p in keep.items():
                        m = items[i] * p / tot; k = self._key(c, hist, strat[1])
                        if k is None:                       # buiten de lijn: het model neemt het over
                            d = leaves.setdefault(hist + (c,), {}); d[i] = d.get(i, 0) + m
                        else:
                            self._push(queue, hist + (c,), strat[1][k], {i: m})
                continue
            # blad: vanaf hier neemt het model het over (realistische leider en verdediging)
            d = leaves.setdefault(hist, {})
            for i, m in items.items():
                d[i] = d.get(i, 0) + m
        # bladeren: per positie de maakkans van het model
        hs = list(leaves)
        flat = [(i, h) for h in hs for i in leaves[h]]
        dd_all = self._dd(flat); o = 0
        for h in hs:
            idx = list(leaves[h]); dd = dd_all[o:o + len(idx)]; o += len(idx)
            st = self._state(h)
            if st['won'] >= self.need or st['ntr'] == 13:
                pm = np.array([1.0 if st['won'] >= self.need else 0.0] * len(idx))
            else:
                res, _ = self._net(idx, h, dd)
                P = Fn.softmax(res, -1).numpy(); cls = np.asarray(dd, float)[:, None] + np.arange(-3, 4)[None]
                pm = (P * (cls >= self.need)).sum(1)
            for r, i in enumerate(idx):
                value[i] += leaves[h][i] * pm[r]
        value = self._level(value)
        return float(self.w @ value), value

    def _push(self, queue, hist, strat, items):
        if hist in queue:
            st0, it0 = queue[hist]
            for i, m in items.items():
                it0[i] = it0.get(i, 0) + m
        else:
            queue[hist] = (strat, dict(items))

    def _level(self, p):
        from . import level as LV, options as O
        if LV.CURRENT is None or (O._loaded and O._loaded[1] and O._loaded[1].get('grp')):
            return p                                # Vkaart 3 krijgt het niveau al als invoer (vkaart.py)
        key = 'b_auction' if self.spec.get('auction') else 'b_no_auction'
        if not LV.available(key):
            return p
        return np.asarray(LV.adjust_p(p, LV.CURRENT, key, self.scoring), float)



# ------------------------------------------------------------------ de vraag in de app
N_START = 30                   # automatisch: begin met zoveel verdelingen en verdubbel
DEPTH_MAX = 7                  # dieper zoeken waar nodig: hoogstens tot deze diepte (combinaties van kansen vragen vaak 5 à 7)
STABLE = 0.005                 # ... tot de beste kaart en zijn kans (binnen dit verschil) niet meer veranderen
AUTO_N_MAX = 960               # automatisch: hoogstens zoveel verdelingen
AUTO_TIME = 900.0              # automatisch: hoogstens zoveel seconden (veiligheid; meestal veel minder)
EQUAL_PP = 0.015               # automatisch: zijn de twee beste lijnen tot op zoveel gelijk (95%), dan is dat het antwoord
DEPTH_MIN_AUTO = 5             # automatisch: niet ondieper dan dit. Ondiep rekent het blad na de laatste keuze nog double
                               # dummy verder en is de kans te hoog; dat kan over twee dieptes gelijk blijven en pas daarna
                               # zakken (3SA-spel van 15-12-2026: ♣B 88% op diepte 2, 83% op 3, 66% op 4)


def _stable(prev, rows):
    """De beste lijn verandert niet meer: dezelfde kans (binnen STABLE), en de vorige beste kaart staat nog binnen STABLE
    van de beste (gelijkwaardige startkaarten mogen van plaats wisselen)."""
    p0, p1 = prev[0]['p_tech'] or 0, rows[0]['p_tech'] or 0
    again = next((r['p_tech'] for r in rows if r['card'] == prev[0]['card']), None) or 0
    return abs(p1 - p0) < STABLE and p1 - again < STABLE


def _dur(sec):
    """Tijd voor op het scherm: '40 s', '3 min'."""
    sec = max(0, int(round(sec)))
    return f'{sec} s' if sec < 90 else f'{int(round(sec / 60))} min'


def _weighted_stats(x, w):
    """Gewogen gemiddelde en standaardfout van x (een waarde per verdeling); effectief aantal uit de gewichten."""
    w = np.asarray(w, float); w = w / w.sum(); m = float(w @ x); ess = 1.0 / float(np.sum(w ** 2))
    var = float(w @ (x - m) ** 2) * ess / max(ess - 1, 1)
    return m, float(np.sqrt(var / max(ess, 1))), ess


# ------------------------------------------------------------------ de laatste stand, om door te rekenen
# Na elke volledige ronde bewaart analyse() de stand van de vraag: welke rondes klaar zijn (verdelingen, diepte, beste
# kaart), hoe lang ze duurden en waar de volgende ronde begint. Die stand staat op schijf, zodat ook na een crash of een
# nieuwe start van de app doorgerekend kan worden. In het geheugen blijft bovendien de laatste uitkomst met de caches
# van de zoekmotor staan (alleen van de laatste vraag), zodat de volgende ronde niets opnieuw hoeft te rekenen.
N_CAP = 3840                   # doorrekenen: hoogstens zoveel verdelingen (vier keer het automatische maximum)
STAND_KEEP = 40                # zoveel standen blijven op schijf (de oudste gaan weg)
_LIVE = {}                     # sleutel -> dict(best, cache, prev): de laatste vraag, met de caches van de zoekmotor


def _los(best):
    """Een uitkomst die niet meer nodig is: maak de Rust-motor los van zijn strategieën, zodat hij meteen vrijkomt."""
    m = getattr((best or {}).get('S'), '_mot', None)
    if m is not None:
        m.vergeet()


def vergeet():
    """De laatste vraag met zijn caches loslaten en het geheugen van de zoekmotor vrijgeven."""
    for x in _LIVE.values():
        _los(x.get('best'))
    _LIVE.clear()
    from . import rengine
    L = rengine._lib
    if L is not None and L.te_live() > 0:
        import gc
        gc.collect()                                # ook motoren van een vraag die met een fout of Stop eindigde


def _stand_dir():
    d = os.environ.get('RDD_STAND_DIR') or os.path.join(
        os.environ.get('APPDATA') or os.path.join(os.path.expanduser('~'), '.config'), 'Single Dummy Solver', 'technisch')
    os.makedirs(d, exist_ok=True)
    return d


def stand_key(known_hands, contract, declarer, played, constraints=None, seed=0, realistic=True, vul='none',
              scoring='IMPs', auction=None, dealer=None, weigh=True, defence=None, mode='manual', **_):
    """Dezelfde vraag: dezelfde handen, contract, gespeelde kaarten, eisen, seed, verdediging, niveau en manier van
    rekenen. Aantal verdelingen, diepte, tijd en geheugen tellen niet: daarmee reken je juist door."""
    from . import level as LV
    blob = json.dumps(dict(h={str(k): str(v) for k, v in sorted((known_hands or {}).items()) if v}, c=contract,
                           d=declarer, p=list(played or []), cons=constraints, seed=seed, real=bool(realistic), vul=vul,
                           scoring=scoring, auction=auction, dealer=dealer, weigh=bool(weigh), defence=defence or DEFENCE,
                           mode=mode, level=LV.CURRENT, v=1), sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:20]


def stand_load(key):
    if not key:
        return None
    try:
        with open(os.path.join(_stand_dir(), key + '.json'), encoding='utf-8') as f:
            s = json.load(f)
        return s if s.get('key') == key else None
    except (OSError, ValueError):
        return None


def _stand_write(data):
    try:
        d = _stand_dir(); p = os.path.join(d, data['key'] + '.json'); tmp = p + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
        os.replace(tmp, p)
        files = sorted((os.path.join(d, x) for x in os.listdir(d) if x.endswith('.json')), key=os.path.getmtime)
        for q in files[:-STAND_KEEP]:
            try:
                os.remove(q)
            except OSError:
                pass
    except OSError:
        pass                                        # doorrekenen is een gemak: zonder schijf rekent de app gewoon


def stand(**kw):
    """De laatste stand van deze vraag (dezelfde velden als analyse), kort; None als er geen is."""
    key = stand_key(**kw); s = stand_load(key)
    if not s or s.get('mode') != kw.get('mode', 'manual'):
        return None
    return dict(status=s.get('status'), reason=s.get('reason'), rounds=s.get('rounds', []), deeper=s.get('deeper', []),
                next_n=s.get('next_n'), n=s.get('n_last'), depth=s.get('depth_last'), best=s.get('best_card'),
                p=s.get('best_p'), saved=s.get('saved'), live=key in _LIVE)


def analyse(known_hands, contract, declarer, played, constraints=None, n=200, depth=2, seed=0, realistic=True,
            vul='none', scoring='IMPs', auction=None, dealer=None, time_limit=120.0, world_filter=None, weigh=True,
            auto=True, trees=True, deepen=True, defence=None, mode='manual', mem_gb=None, resume=False):
    """Technisch afspelen: per kaart van wie aan zet is (leider of dummy) de technische kans, de realistische kans en
    het DD-gemiddelde, met de lijn (in woorden en als boom). Zie de uitleg bovenaan dit bestand.
    auto: begin met N_START verdelingen en verdubbel tot n, tot de beste lijn aantoonbaar (95%) beter is dan de tweede of
    de tijd op is. Per aantal verdelingen eerst diepte 1, dan 2, ... tot depth. Is de tijd op tijdens een diepte, dan telt
    die diepte niet: het antwoord is het laatste volledige resultaat (nooit half double dummy). Diepte 1 bij het eerste
    aantal rekent altijd af. Een resultaat met meer verdelingen vervangt een dieper resultaat met minder verdelingen niet.
    deepen: is er daarna tijd over, dan zoekt het met het laatste aantal verdelingen dieper (tot DEPTH_MAX), tot de beste
    kaart en zijn kans niet meer veranderen.
    defence: 'random' (standaard, snel) of 'adv_opt' (strikt: tussen even goede kaarten steeds de slechtste voor de
    leider; veel trager als de tegenspelers veel even goede afgooiers hebben).
    mode 'auto': de app kiest zelf verdelingen, diepte en tijd. Eerst N_START verdelingen en dieper tot de beste kaart en
    zijn kans niet meer veranderen (dat is de diepte voor de rest); daarna meer verdelingen (hoogstens AUTO_N_MAX) tot de
    beste lijn aantoonbaar beter is dan de volgende, of tot de twee tot op EQUAL_PP gelijk zijn. Onderweg zegt de
    voortgang hoe lang de lopende ronde nog ongeveer duurt. n, depth, time_limit, auto en deepen tellen dan niet.
    resume: doorrekenen vanaf de laatste stand van dezelfde vraag (zie stand_key). De rondes die klaar zijn tellen mee;
    de volgende ronde begint waar de vorige ophield (na Stop, tijd, geheugen of een crash: de ronde die niet af kwam).
    Was de vorige berekening klaar, dan rekent het verder met twee keer zoveel verdelingen (hoogstens N_CAP).
    Stop tijdens de berekening geeft het laatste volledige resultaat terug, met een waarschuwing, zodat je daarna kunt
    doorrekenen."""
    t0 = time.time(); deadline = t0 + (AUTO_TIME if mode == 'auto' else float(time_limit))
    from . import rengine
    rengine.lib()
    key = None if world_filter is not None else stand_key(
        known_hands, contract, declarer, played, constraints=constraints, seed=seed, realistic=realistic, vul=vul,
        scoring=scoring, auction=auction, dealer=dealer, weigh=weigh, defence=defence, mode=mode)
    old = stand_load(key) if resume else None
    if old and old.get('mode') != mode:
        old = None
    live = _LIVE.get(key) if old else None
    if live is None:
        vergeet()                                   # caches van een andere vraag (of van een nieuwe start): geheugen vrij
    mem_budget = rengine.set_mem(mem_gb); mem_peak = 0; mem_clears = 0      # geheugenbudget van de Rust-motor (GB)
    mem_note = None
    if mem_budget < rengine.MEM_ASKED - 0.01:
        gb = lambda x: f'{x:.1f}'.rstrip('0').rstrip('.').replace('.', ',')
        mem_note = (f'Geheugen voor de zoekmotor: {gb(mem_budget)} GB in plaats van {gb(rengine.MEM_ASKED)} GB, want meer is er op '
                    f'deze computer nu niet vrij.')
    sizes = []
    m = min(N_START, n) if auto else n
    while True:
        sizes.append(m)
        if m >= n: break
        m = min(2 * m, n)
    rounds = []; deeper = []; best = None; cache = None; prev = None; warnings = []; real_err = None; stopped = None
    reason = None; times = {}; d_target = None; n_prev = None; n_try = None; next_n = None; cancelled = False
    resumed = None
    if live is not None:
        best, cache, prev = live['best'], live['cache'], live['prev']
    if old:
        rounds = [dict(r, vorige=True) for r in old.get('rounds', [])]
        deeper = [dict(x, vorige=True) for x in old.get('deeper', [])]
        times = {(int(a), int(b)): float(c) for a, b, c in old.get('times', [])}
        resumed = dict(status=old.get('status'), n=old.get('n_last'), depth=old.get('depth_last'), live=live is not None)
        next_n = old.get('next_n')

    def save(status):
        if not key:
            return
        b = best['rows'][0] if best is not None else None
        _stand_write(dict(key=key, saved=round(time.time()), mode=mode, status=status, reason=reason,
                          next_n=None if not next_n else int(next_n), d_target=d_target,
                          n_last=len(best['worlds']) if best is not None else (old or {}).get('n_last'),
                          depth_last=best['depth_done'] if best is not None else (old or {}).get('depth_last'),
                          rounds=[{k: v for k, v in r.items() if k != 'vorige'} for r in rounds],
                          deeper=[{k: v for k, v in x.items() if k != 'vorige'} for x in deeper],
                          times=[[a, d2, round(c, 2)] for (a, d2), c in times.items()],
                          best_card=b['card'] if b else (old or {}).get('best_card'),
                          best_p=(None if b['p_tech'] is None else round(float(b['p_tech']), 4)) if b else (old or {}).get('best_p')))
        if best is not None:
            _LIVE.clear(); _LIVE[key] = dict(best=best, cache=cache, prev=prev)

    try:
        if mode == 'auto':
            sizes = []; deepen = False
            n_cur = N_START; n_max = AUTO_N_MAX
            if old:
                d_target = old.get('d_target'); n_prev = old.get('n_last')
                if d_target and d_target < DEPTH_MIN_AUTO:
                    d_target = None                     # stand van voor DEPTH_MIN_AUTO: de diepte opnieuw bepalen
                if next_n:
                    n_cur = int(next_n)
                pts = [(r['n'], r['mem_mb']) for r in rounds if r.get('mem_mb')]
                if pts and n_cur > pts[-1][0]:          # ook bij doorrekenen: de ronde moet in het huidige budget passen
                    ex = 1.5
                    if len(pts) >= 2 and pts[-1][0] > pts[-2][0] and pts[-2][1] > 0:
                        ex = min(2.0, max(1.0, math.log(pts[-1][1] / pts[-2][1]) / math.log(pts[-1][0] / pts[-2][0])))
                    room = 0.8 * 0.75 * mem_budget * 1024     # in MB, zoals mem_mb
                    if pts[-1][1] * (n_cur / pts[-1][0]) ** ex > room:
                        n_cur = max(pts[-1][0] if live is None else pts[-1][0] + 1, int(pts[-1][0] * (room / pts[-1][1]) ** (1 / ex)))
                n_max = max(AUTO_N_MAX, n_cur)
            while True:
                n_try = n_cur
                st, known, worlds, info = setup(known_hands, contract, declarer, played, constraints, n_cur, seed, world_filter)
                Rz = None; ess = None
                if realistic:
                    try:
                        Rz = Realistic(worlds, info, vul=vul, scoring=scoring, auction=auction, dealer=dealer)
                        ess = float(1 / np.sum(Rz.w ** 2))
                    except FileNotFoundError as e:
                        real_err = f'Realistisch niet beschikbaar: {e}'
                    except progress.Cancelled:
                        raise
                    except Exception as e:
                        real_err = f'Realistisch mislukt: {type(e).__name__}: {e}'
                weights = Rz.w if (Rz is not None and weigh) else None
                same = prev is not None and worlds[:len(prev)] == prev
                S = Search(worlds, known, info['declarer'], info['strain'], info['need'], st, depth=2, weights=weights,
                           cache=cache if same else None, defence=defence)
                rows = None; done = 0; order = None; prev_rows = None; d = 0
                while True:
                    d += 1
                    if d > (d_target or DEPTH_MAX):
                        break
                    eta = None                         # de rest van deze ronde, geschat uit de vorige ronde
                    if n_prev is not None:
                        eta = sum(times.get((n_prev, k), 0.0) for k in range(d, (d_target or d) + 1)) * len(worlds) / n_prev
                    lab = f' ({len(worlds)} verdelingen, diepte {d})'
                    t1 = time.time()
                    try:
                        rows_d = S.run(d, None if (d == 1 and not rounds) else deadline, label=lab, order=order, eta=eta)
                    except OutOfTime as e:
                        stopped = f'diepte {d} met {len(worlds)} verdelingen'; reason = e.reason
                        break
                    times[(len(worlds), d)] = time.time() - t1
                    rows = rows_d; done = d; order = {r['card']: r['p_tech'] for r in rows if r['p_tech'] is not None}
                    if d_target is None and prev_rows is not None and d >= DEPTH_MIN_AUTO and _stable(prev_rows, rows):
                        d_target = d; break             # dieper verandert niets meer: dit is de diepte voor de rest
                    prev_rows = rows
                if d_target is None:
                    d_target = max(done, 1)
                if rows is None or (best is not None and done < best['depth_done']):
                    next_n = n_try; break               # deze ronde kwam niet af: doorrekenen begint hier
                cache = (S.leafcache, S.sdcache, S._mot); prev = worlds; n_prev = len(worlds)
                b = rows[0]; wts = S.weights; fb = S.world_frac(b['won_set']); second = None
                for r in rows[1:]:
                    fs = S.world_frac(r['won_set']) if r['won_set'] is not None else r['dd_win']
                    if np.any(np.abs(fb - fs) > 1e-9):
                        second = r; break
                if second is None:
                    diff, se, ess_r = 1.0, 0.0, 1.0 / float(np.sum(wts ** 2))
                else:
                    diff, se, ess_r = _weighted_stats(fb - fs, wts)
                z = float('inf') if se == 0 else diff / se
                mem_peak = max(mem_peak, S.mem_peak); mem_clears += S.mem_clears
                rounds.append(dict(n=len(worlds), depth=done, best=b['card'], p=round(b['p_tech'], 4), mem_mb=S.mem_peak >> 20,
                                   second=None if second is None else second['card'], diff=round(diff, 4),
                                   z=None if not np.isfinite(z) else round(z, 2), seconds=round(time.time() - t0, 1)))
                _los(best)                              # de vorige ronde is niet meer nodig
                best = dict(S=S, rows=rows, info=info, worlds=worlds, Rz=Rz, ess=ess, weights=weights, depth_done=done, z=z, diff=diff,
                            ess_r=ess_r, order=order)
                need = n_cur * (1.96 / z) ** 2 if z > 0 else 4 * n_cur
                n_next = int(min(n_max, 4 * n_cur, max(2 * n_cur, math.ceil(need * 1.1))))
                if z > 1.96:
                    reason = 'vast'
                elif 1.96 * se < EQUAL_PP and abs(diff) < EQUAL_PP:
                    reason = 'gelijk'
                elif stopped or time.time() > deadline:
                    reason = reason or 'tijd'
                elif len(worlds) < n_cur or n_cur >= n_max:
                    reason = 'max'
                # Meer verdelingen vragen meer geheugen. De caches mogen tot de helft van het Rust-deel groeien en worden
                # daarboven geleegd; zat deze ronde al dicht bij de grens van het Rust-deel, dan past een grotere niet.
                elif S.mem_peak > 0.8 * 0.75 * mem_budget * (1 << 30):
                    reason = 'geheugen'
                if not reason and S.mem_peak > 0:
                    # De volgende ronde moet in het geheugen passen: het geheugen groeit sneller dan het aantal verdelingen
                    # (exponent uit de laatste twee rondes, anders 1,5). Past de geplande ronde niet, dan een kleinere;
                    # is ook die niet de moeite (minder dan anderhalf keer zoveel), dan stopt het hier met 'geheugen'.
                    pts = [(r['n'], r['mem_mb']) for r in rounds if r.get('mem_mb')]
                    ex = 1.5
                    if len(pts) >= 2 and pts[-1][0] > pts[-2][0] and pts[-2][1] > 0:
                        ex = min(2.0, max(1.0, math.log(pts[-1][1] / pts[-2][1]) / math.log(pts[-1][0] / pts[-2][0])))
                    room = 0.8 * 0.75 * mem_budget * (1 << 30)
                    if S.mem_peak * (n_next / len(worlds)) ** ex > room:
                        n_fit = int(len(worlds) * (room / S.mem_peak) ** (1 / ex))
                        if n_fit < 1.5 * len(worlds):
                            reason = 'geheugen'
                        else:
                            n_next = n_fit
                if reason in ('vast', 'gelijk', 'max'):
                    next_n = min(N_CAP, 2 * len(worlds)); break
                next_n = n_next
                if reason:
                    break
                save('bezig')                           # na elke ronde: bij een crash rekent doorrekenen vanaf hier
                n_cur = n_next
            depth = best['depth_done'] if best is not None else 1
        if mode != 'auto' and old:
            nl = old.get('n_last') or 0
            if live is not None and old.get('status') == 'klaar':
                sizes = [min(N_CAP, 2 * nl)]             # alles was klaar: verder met twee keer zoveel verdelingen
            elif live is not None:
                sizes = [m for m in sizes if m > nl]     # de rondes die nog niet af waren; daarna eventueel dieper
            else:
                start = int(next_n or nl or sizes[0])
                sizes = [start] + [m for m in sizes if m > start]
        for k, m in enumerate(sizes):
            n_try = m
            st, known, worlds, info = setup(known_hands, contract, declarer, played, constraints, m, seed, world_filter)
            Rz = None; ess = None
            if realistic:
                try:
                    Rz = Realistic(worlds, info, vul=vul, scoring=scoring, auction=auction, dealer=dealer)
                    ess = float(1 / np.sum(Rz.w ** 2))
                except FileNotFoundError as e:
                    real_err = f'Realistisch niet beschikbaar: {e}'
                except progress.Cancelled:
                    raise
                except Exception as e:                  # technisch blijft bruikbaar
                    real_err = f'Realistisch mislukt: {type(e).__name__}: {e}'
            weights = Rz.w if (Rz is not None and weigh) else None
            same = prev is not None and worlds[:len(prev)] == prev
            dm = depth if best is None else max(depth, best['depth_done'])     # doorrekenen: minstens zo diep als de stand
            S = Search(worlds, known, info['declarer'], info['strain'], info['need'], st, depth=dm, weights=weights,
                       cache=cache if same else None, defence=defence)
            rows = None; done = 0; order = None
            for d in range(1, dm + 1):
                try:
                    rows = S.run(d, None if (d == 1 and not rounds) else deadline, label=f' ({len(worlds)} verdelingen, diepte {d})',
                                 order=order)
                    done = d; order = {r['card']: r['p_tech'] for r in rows if r['p_tech'] is not None}
                except OutOfTime:
                    stopped = f'diepte {d} met {len(worlds)} verdelingen'
                    break
            if rows is None or (best is not None and done < best['depth_done']):
                next_n = m; break                       # niet zo diep gekomen als met minder verdelingen: dat resultaat telt
            cache = (S.leafcache, S.sdcache, S._mot); prev = worlds
            b = rows[0]; wts = S.weights; fb = S.world_frac(b['won_set']); second = None
            for r in rows[1:]:                          # de eerste kaart die in minstens een verdeling anders uitkomt
                fs = S.world_frac(r['won_set']) if r['won_set'] is not None else r['dd_win']
                if np.any(np.abs(fb - fs) > 1e-9):
                    second = r; break
            if second is None:                          # alle kaarten even goed of maar een kaart: niets te beslissen
                diff, se, ess_r = 1.0, 0.0, 1.0 / float(np.sum(wts ** 2))
            else:
                diff, se, ess_r = _weighted_stats(fb - fs, wts)
            z = float('inf') if se == 0 else diff / se
            rounds.append(dict(n=len(worlds), depth=done, best=b['card'], p=round(b['p_tech'], 4),
                               second=None if second is None else second['card'],
                               diff=round(diff, 4), z=None if not np.isfinite(z) else round(z, 2), seconds=round(time.time() - t0, 1)))
            _los(best)                                  # de vorige ronde is niet meer nodig
            best = dict(S=S, rows=rows, info=info, worlds=worlds, Rz=Rz, ess=ess, weights=weights, depth_done=done, z=z, diff=diff,
                        ess_r=ess_r, order=order)
            next_n = m if done < dm else (sizes[k + 1] if k + 1 < len(sizes) else min(N_CAP, 2 * len(worlds)))
            save('bezig')
            if done < dm or z > 1.96 or time.time() > deadline:
                break
        if deepen and best is not None and best['depth_done'] >= depth and time.time() < deadline:
            S = best['S']; prev_rows = best['rows']; d = best['depth_done']
            while d < DEPTH_MAX and time.time() < deadline:
                d += 1
                try:
                    rows = S.run(d, deadline, label=f" ({len(best['worlds'])} verdelingen, diepte {d})", order=best['order'])
                except OutOfTime:
                    stopped = f"diepte {d} met {len(best['worlds'])} verdelingen"
                    break
                b0, b1 = prev_rows[0], rows[0]
                change = abs((b1['p_tech'] or 0) - (b0['p_tech'] or 0))
                deeper.append(dict(depth=d, best=b1['card'], p=round(b1['p_tech'], 4), seconds=round(time.time() - t0, 1)))
                best.update(rows=rows, depth_done=d, order={r['card']: r['p_tech'] for r in rows if r['p_tech'] is not None})
                fb = S.world_frac(b1['won_set']); wts = S.weights; z = float('inf'); diff = 1.0
                for r in rows[1:]:
                    fs = S.world_frac(r['won_set']) if r['won_set'] is not None else r['dd_win']
                    if np.any(np.abs(fb - fs) > 1e-9):
                        diff, se, best['ess_r'] = _weighted_stats(fb - fs, wts); z = float('inf') if se == 0 else diff / se
                        break
                best.update(z=z, diff=diff)
                save('bezig')
                if b1['card'] == b0['card'] and change < STABLE:
                    break                               # niets veranderd: dieper zoeken voegt hier niets toe
                prev_rows = rows
    except progress.Cancelled:
        cancelled = True; next_n = n_try or next_n
        save('afgebroken')
        if best is None:
            raise
    if best is None:
        raise RuntimeError('technisch afspelen: geen resultaat')
    if cancelled:
        status = 'afgebroken'
    elif mode == 'auto':
        status = 'klaar' if reason in ('vast', 'gelijk', 'max') else (reason or 'klaar')
    else:
        status = 'tijd' if stopped else 'klaar'
    save(status)
    S, rows, info, worlds, Rz = best['S'], best['rows'], best['info'], best['worlds'], best['Rz']
    weights, ess = best['weights'], best['ess']
    # na Stop: het laatste volledige resultaat afmaken (realistisch, lijnen); een tweede Stop breekt ook dit af
    with (progress.cancellable() if cancelled else contextlib.nullcontext()):
        if Rz is not None:
            try:
                for k, r in enumerate(rows):
                    progress.report('realistisch', k, len(rows))
                    r['p_real'], _ = Rz.evaluate(r['strategy'])
                progress.report('realistisch', len(rows), len(rows))
            except progress.Cancelled:
                raise
            except Exception as e:
                real_err = f'Realistisch mislukt: {type(e).__name__}: {e}'
        if real_err:
            warnings.append(real_err)
        if mem_note:
            warnings.append(mem_note)
        if cancelled:
            warnings.append(f"Afgebroken bij {n_try} verdelingen. De getallen zijn het laatste volledige resultaat: "
                            f"{len(best['worlds'])} verdelingen op diepte {best['depth_done']}. Met Doorrekenen gaat de "
                            f"berekening hier verder.")
        elif mode == 'auto':
            if reason in ('tijd', 'geheugen') and stopped:
                warnings.append(f"{'De tijd' if reason == 'tijd' else 'Het geheugen'} was op bij {stopped}. De getallen zijn het "
                                f"volledige resultaat met {len(best['worlds'])} verdelingen op diepte {best['depth_done']}.")
            elif reason == 'geheugen':
                warnings.append(f"Meer verdelingen passen niet in het geheugen voor de zoekmotor ({str(round(mem_budget, 1)).replace('.', ',')} GB). De getallen "
                                f"zijn het volledige resultaat met {len(best['worlds'])} verdelingen op diepte {best['depth_done']}.")
        elif best['depth_done'] < depth:
            warnings.append(f"Zoekdiepte {best['depth_done']} van {depth}: de tijd ({time_limit:.0f} s) was op bij {stopped}. "
                            f"De getallen zijn het volledige resultaat op diepte {best['depth_done']}.")
        elif stopped and rounds and best['worlds'] is not None and len(best['worlds']) < n and not best['z'] > 1.96:
            warnings.append(f"De tijd ({time_limit:.0f} s) was op bij {stopped}. De getallen zijn het volledige resultaat met "
                            f"{len(best['worlds'])} verdelingen op diepte {best['depth_done']}.")
        nw = len(worlds); neff = best['ess_r']
        moe = lambda p: float(1.96 * np.sqrt(max(p * (1 - p), 0.0) / max(neff, 1)))
        top = rows[0]['p_tech']
        scale = nw / max(neff, 1)                       # gewogen: meer verdelingen nodig voor hetzelfde effectieve aantal
        n_for_5 = int(math.ceil(top * (1 - top) * (1.96 / 0.05) ** 2 * scale)) if 0 < top < 1 else nw
        z = best['z']; diff = best['diff']
        decided = z > 1.96
        n_for_decision = None if decided or diff <= 0 or not np.isfinite(z) or z <= 0 else int(math.ceil(nw * (1.96 / z) ** 2))
        if not old and sizes and len(worlds) < sizes[min(len(rounds), len(sizes)) - 1]:
            warnings.append(f'Maar {len(worlds)} verdelingen passen bij de eisen en het spel tot nu toe.')
        cards = []
        for r in rows:
            cards.append(dict(card=r['card'], cards=r['cards'],
                              p_tech=None if r['p_tech'] is None else round(r['p_tech'], 4), p_tech_max=round(r['p_tech_max'], 4),
                              p_tech_moe=round(moe(r['p_tech'] if r['p_tech'] is not None else r['p_tech_max']), 4),
                              p_real=None if r.get('p_real') is None else round(r['p_real'], 4),
                              dd_make=round(r['dd_make'], 4), e_dd=round(r['e_dd'], 2), line=describe(r['strategy']),
                              tree=S.tree(r['strategy']) if trees and r['p_tech'] is not None else None))
    from . import level as LV
    return dict(contract=f"{info['level']}{info['strain'].replace('N', 'NT')}{'X' * info['dbl']}", declarer=info['declarer'],
                mover=info['mover'], need=info['need'], won=info['won'], tricks_done=info['tricks_done'], depth=depth,
                depth_done=best['depth_done'], deeper=deeper, layouts=nw, mode=mode, auto_reason=reason, n_requested=n, auto=auto, rounds=rounds, decided=decided,
                z=None if not np.isfinite(z) else round(z, 2), n_for_5pp=n_for_5, n_for_decision=n_for_decision,
                seed=seed, defence=S.defence_mode, ess=None if ess is None else round(ess, 1), weighted=weights is not None, cards=cards,
                nodes=S.nodes, dd_positions=S.dd_calls, seconds=round(time.time() - t0, 1), time_limit=time_limit,
                level=LV.CURRENT, warnings=warnings, cancelled=cancelled, resumed=resumed,
                stand=None if not key else dict(status=status, next_n=next_n, can_resume=bool(next_n)),
                memory=dict(budget_gb=mem_budget, peak_mb=max(mem_peak, getattr(S, 'mem_peak', 0)) >> 20, clears=mem_clears + (0 if mode == 'auto' else getattr(S, 'mem_clears', 0))))
