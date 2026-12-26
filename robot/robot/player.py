"""De speler: krijgt alleen wat zijn stoel mag zien en geeft een kaart terug.

  B = Board(dealer='N', vul='none', auction='1N P 3N P P P', scoring='IMPs')
  p = Player(); p.lead(B, hand) ; p.card(B, {'S': hand, 'N': dummy}, played)

Stappen per kaart: (1) maar een zinnige kaart: spelen; (2) HandNet trekt n verdelingen die passen bij bieding, spel en eigen
hand; (3) Vkaart 4 (v10.3 plus Vkaart 4 bij de uitkomst) geeft per kaart en verdeling de kans op elk aantal slagen; (4) de
verwachte IMP's of matchpunten kiezen, met een kleine stem voor wat mensen met deze kaarten spelen (HandNet)."""
import contextlib, io, os, sys, time
import numpy as np, torch, torch.nn.functional as Fn
HERE = os.path.dirname(os.path.abspath(__file__))
# motor/ is een vaste kopie van de rekencode van rdd (22 december 2026), zodat wijzigingen in de app de robot niet raken
RDD = os.environ.get('RDD_HOME') or os.path.abspath(os.path.join(HERE, '..', 'motor'))
if not os.environ.get('RDD_WEIGHTS'):
    for _w in (os.path.join(RDD, 'weights'), os.path.join(HERE, '..', '..', 'rdd', 'weights')):
        if os.path.exists(os.path.join(_w, 'vkaart.json')): os.environ['RDD_WEIGHTS'] = os.path.abspath(_w); break
    else: raise FileNotFoundError('gewichten niet gevonden: zet RDD_WEIGHTS op de map rdd/weights')
if RDD not in sys.path: sys.path.insert(0, RDD)
from . import handnet as HN
from rdd import options as O, dds, fastplay as FP, vk4, deal as DL, api, level as LV
SEATS, SU, RK, ST = 'NESW', 'SHDC', 'AKQJT98765432', 'CDHSN'
CI = {s + r: i * 13 + j for i, s in enumerate(SU) for j, r in enumerate(RK)}; CARDS = [s + r for s in SU for r in RK]
IMP = np.array([15, 45, 85, 125, 165, 215, 265, 315, 365, 425, 495, 595, 745, 895, 1095, 1295, 1495, 1745, 1995, 2245, 2495, 2995, 3495, 3995])
def imps(d): d = np.asarray(d); return np.sign(d) * np.searchsorted(IMP, np.abs(d), side='right')
def score(level, strain, dbl, vul, tricks):
    """punten voor de leider"""
    need = level + 6; m = (1, 2, 4)[dbl]
    if tricks < need:
        n = need - tricks
        if not dbl: return -n * (100 if vul else 50)
        pts = sum((200 if i == 0 else 300) if vul else (100 if i == 0 else 200 if i < 3 else 300) for i in range(n)); return -pts * (1 if dbl == 1 else 2)
    per = 20 if strain in 'CD' else 30; base = (per * level + (10 if strain == 'N' else 0)) * m; over = tricks - need
    s = base + (300 if not vul else 500) * (base >= 100) + 50 * (base < 100) + 50 * (0, 1, 2)[dbl]
    s += over * (per if not dbl else (200 if vul else 100) * dbl)
    if level == 6: s += 750 if vul else 500
    if level == 7: s += 1500 if vul else 1000
    return s
def calls_of(a):
    a = a.split() if isinstance(a, str) else list(a); m = {'PASS': 'P', 'D': 'X', 'DBL': 'X', 'R': 'XX', 'RDBL': 'XX'}
    return [m.get(c.upper(), c.upper().replace('NT', 'N')) for c in a]
class Board:
    def __init__(s, dealer, vul, auction, scoring='IMPs', system='mens'):
        s.system = system                                             # 'ben': de bieding komt van Ben, 'mens': van een gewoon veld
        s.uid = object(); s.dealer, s.vul, s.scoring = dealer, {'n-s': 'NS', 'ns': 'NS', 'e-w': 'EW', 'ew': 'EW', 'both': 'both', 'all': 'both'}.get(str(vul).lower(), 'none'), scoring
        s.calls = calls_of(auction); d = SEATS.index(dealer); last = None; s.dbl = 0; first = {}
        for i, c in enumerate(s.calls):
            w = (d + i) % 4
            if c == 'X': s.dbl = 1
            elif c == 'XX': s.dbl = 2
            elif c != 'P': last = (int(c[0]), c[1], w); s.dbl = 0; first.setdefault((w % 2, c[1]), w)
        if last is None: raise ValueError('rondpas')
        s.mensen = set(); s.level, s.strain = last[:2]; s.dec = SEATS[first[last[2] % 2, last[1]]]; s.di = SEATS.index(s.dec); s.need = s.level + 6
        s.decvul = s.vul == 'both' or s.vul == ('NS' if s.dec in 'NS' else 'EW'); s.oppvul = s.vul == 'both' or (s.vul not in ('none',) and not s.decvul)
        s.trump = s.strain if s.strain in SU else None; s.want = (s.level - 1) * 5 + ST.index(s.strain)
        tok = []; lb = 35; w = (d - s.di) % 4
        for c in s.calls:
            if c == 'P': tok.append(140 + lb * 4 + w)
            elif c == 'X': tok.append(284 + lb * 4 + w)
            elif c == 'XX': tok.append(424 + lb * 4 + w)
            else: lb = (int(c[0]) - 1) * 5 + ST.index(c[1]); tok.append(lb * 4 + w)
            w = (w + 1) % 4
        s.auc = np.full(40, -1, np.int16); s.auc[:min(40, len(tok))] = tok[:40]
        s.meta = np.array([s.want, s.dbl, int(s.decvul), int(s.oppvul), {'M': 1, 'B': 2}.get(scoring[:1].upper(), 0), (d - s.di) % 4, 0, 0], np.int64)
        s.pts = np.array([score(s.level, s.strain, s.dbl, s.decvul, t) for t in range(14)]); s.cons = None
    def rel(s, seat): return (SEATS.index(seat) - s.di) % 4
    def seat(s, rel): return SEATS[(s.di + rel) % 4]
def load_handnet(path):
    d = torch.load(path, map_location='cpu', weights_only=False); n = HN.HandNet(*d['cfg']); n.load_state_dict(d['sd']); return n.eval()
EXPECT = {}
def cache_expect():
    """de verwachting vanuit een zicht dat voor meer verdelingen gelijk is, maar een keer uitrekenen"""
    from rdd import bidfreq as BF
    import importlib; E = importlib.import_module('rdd.engine')
    CF = E._CF3
    if getattr(CF, '_robot', False): return
    from . import snel
    if not os.environ.get('ROBOT_TRAAG'): snel.zet(CF, BF); CF._expect_box = None
    BF.wrap(CF); f0 = CF._expect; mem = EXPECT
    def f(rng, unk, k, boxes, tries):
        key = (unk.tobytes(), k, repr(boxes), repr(getattr(BF._loc, 'keys', None)))
        if key not in mem:
            if len(mem) > 4000: mem.clear()
            mem[key] = f0(rng, unk, k, boxes, tries)
        return mem[key]
    CF._expect = f; CF._robot = True
def half(net, dt):
    """rekenen in halve precisie, uitkomst weer in gewone"""
    if dt == torch.float32 or getattr(net, '_half', False): return
    f0 = net.forward
    def f(*a, **k):
        with torch.autocast('cpu', dtype=dt): r = f0(*a, **k)
        return tuple(x.float() for x in r) if isinstance(r, tuple) else r.float()
    net.forward = f; net._half = True
def mogelijk(O, m):
    """welke verdelingen (n,52) passen bij de zetels die elke verborgen kaart nog kan hebben (bitmasker m uit HN.features)"""
    b = m[0].numpy().astype(np.int64); return ((b == 0) | ((b >> np.minimum(O, 3).astype(np.int64)) & 1 > 0)).all(1)
# partner en tegenpartij spelen onze afspraken; tegen Ben of onbekenden: zij='mens', en tegen Ben ook kben=1 (Bens kaarten lezen met Bens netten)
SIG = dict(wij='xavier', zij='xavier'); TEGEN_BEN = dict(kben=1, rij=1, sig=dict(wij='xavier', zij='mens')); SNEL = dict(kap=24, kapv=1, poort=.005); OUD = dict(gelijk=0, bayes=0, sig=None, slag=0., nv=0, trek=256, vloer=.005, kt=.75)
class Player:
    def __init__(s, n=48, lam=0.02, dd=1.0, lam_lead=0.2, handnet=None, seed=0, level=None, sig=SIG, ruim=4, tol=.15, tol_sl=.08, bayes=1, trek=384, macht=12., vloer=.002, kt=1., kijk=0, gk=1.0, marge=.6, breed=3, slag=.5, nv=160, nk=24, kben=0, dd_lead=None, vk=1, gelijk=1, rij=0, bon_sa=0., kap=0, kapv=4, poort=0., etiket=0, nlead=0, trouw=0, afg=0., lam_voor=None, bl=0., bm=0, kbm=1., kijk_sa=0, plan=0, plan_gew=1., plan_eind=36, plan_van=1, plan_sa=0, vers=0, tel=0, telt=0, bijna=0., lia=0, snelt=0, startben=0, spiegel=0., door=0., heel=0, beeld=0):
        from . import afspraken as AF
        s.AF, s.sig, s.ruim, s.tol, s.tol_sl = AF, sig, ruim, tol, tol_sl     # sig: None of {'wij': soort, 'zij': soort} (zie afspraken.py)
        s.beeld, s.laat, s.beelden = beeld, None, {}                  # beeld.py: 1 = het leesbare beeld van de vier handen in info['beeld'] (kiest zelf niets)
        s.heel = heel                                                 # heel.py: netten met hele getallen, gezet in bench.varianten.warm
        s.spiegel, s.door, s.mir, s.lijn = spiegel, door, None, None     # spiegel.py: bij hoogstens zoveel IMP's verschil de kaart die de tegenstanders het minst vertelt; door: idem, doorgaan met de kleur waaraan de leider bezig was
        s.startben, s.dwang = startben, None                         # meting: uitkomen met de kaart die Ben in dezelfde hand en hetzelfde contract koos (bench.speel vult dwang)
        s.snelt, s.vol = snelt, (nv, kap, trek)                      # snelt: in troefcontracten de helft van de verdelingen (in SA kostte dat 0,19 IMP per spel)
        s.bijna = bijna                                               # bijna gelijk (IMP's): dan beslist het net, zoals Creole doet
        if lia: from . import lia as LI; LI.zet()                     # seinen met de voorwaarden van Lia (lia.py), voor schrijver en lezer
        s.tel, s.telt, s.meer = tel, telt, 1                          # tellen.py: in SA resp. troef zoveel keer meer verdelingen als de telling zegt dat het erom gaat
        from . import plan as PL; s.pl, s.plan, s.plan_gew, s.plan_eind, s.plan_van, s.plan_sa = PL.Plan(s, vers=int(vers)) if plan else None, int(plan), plan_gew, plan_eind, plan_van, plan_sa; s.orakel = None; s.bm, s.kbm, s.kijk_sa = bm, kbm, kijk_sa; s.bl = bl; s.afg, s.trouw, s.lam_voor = afg, trouw, lam_voor; s.lz = AF.Lezer(s); c0 = s.lz.corr; s.lz.corr = (lambda B, own, pc, ps, wie: c0(B, own, pc, ps, wie) - c0(B, own, pc[:1], ps[:1], wie)) if startben else c0; s.bayes, s.trek, s.kt = bayes, trek, kt
        from . import vooruit as VU; s.vu, s.gk, s.marge = VU.Vooruit(s, kijk or 1, breed) if kijk or kijk_sa else None, gk, marge; s.kijk_alles = kijk
        if bayes: from . import weger as WG; s.wg = WG.Weger(s, macht, vloer, kben=kben, rij=rij)
        s.slag, s.nv, s.nk, s.vk = slag, nv, nk, vk; s.gelijk, s.bon_sa, s.kap, s.kapv, s.poort, s.etiket, s.nlead = gelijk, bon_sa, kap, kapv, poort, etiket, nlead; s.pt = __import__('robot.poort', fromlist=['Poort']).Poort() if poort > 0 else None; s.dd_lead = dd if dd_lead is None else dd_lead; s.n, s.lam, s.dd, s.lam_lead = n, lam, dd, lam_lead; s.pool = {}; O._rdd_play(); cache_expect(); s.net, s.lab = O.load(); s.R = O._rdd_play(); s.hn = load_handnet(handnet or os.path.join(HERE, 'handnet.pt')); s.gen = torch.Generator().manual_seed(seed); s.rng = np.random.default_rng(seed); LV.set_level(level, level)
        s.dt = torch.bfloat16 if torch.backends.cpu.get_cpu_capability() == 'AVX512' else torch.float32
        s.m0 = api.engine().model('no_auction')
        for net in (s.net.net, s.m0.net): half(net, s.dt)
    def wie(s, B, viewer):
        """hoe wij de kaarten van elke verborgen tegenspeler lezen: partner volgens 'wij', tegenstanders volgens 'zij'"""
        if not s.sig: return {}
        v = SEATS.index(viewer); du = (B.di + 2) % 4; return {x: s.sig['wij' if x % 2 == v % 2 else 'zij'] for x in range(4) if x not in (v, B.di, du)} | ({B.di: 'ben'} if v != B.di and s.sig['zij'] == 'ben' else {})
    # -------------------------------------------------------------- HandNet
    def look(s, B, hands, played, viewer):
        own = np.zeros((1, 52), np.int8); seats = s.R.history_seats(played, s.R.LHO[B.dec], B.trump)[0]
        # onbekende kaarten krijgen voorlopig een geldige zetel, alleen om de aantallen te tellen
        kn = {CI[c]: B.rel(x) for x, h in hands.items() for c in h}; kn.update({CI[c]: B.rel(w) for c, w in zip(played, seats)})
        room = [13] * 4
        for r in kn.values(): room[r] -= 1
        fill = [r for r in range(4) for _ in range(room[r])]; it = iter(fill)
        for c in range(52): own[0, c] = kn[c] if c in kn else next(it)
        pl = np.full((1, 52), -1, np.int8); pl[0, :len(played)] = [CI[c] for c in played]
        tok = np.empty((1, HN.ML), np.int32); m = np.zeros((1, 52), np.int8); cnt = np.zeros((1, 4), np.int64)
        HN.features(own, pl, B.auc[None], B.meta[None], np.array([len(played)]), np.array([B.rel(viewer)]), tok, m, cnt); L = int((tok != HN.NTOK - 1).sum())
        T = tok[:, :L] if not (B.system == 'ben' and getattr(s.hn, 'dom', 0)) else np.concatenate([tok[:, :L], [[HN.NTOK]]], 1).astype(np.int32)
        for c, r in (s.orakel or {}).items():                         # alleen voor metingen (bench/seinplafond.py): kaarten waarvan de plek verklapt is
            if m[0, c]: kn[c] = r; cnt[0, r] -= 1; m[0, c] = 0
        with torch.inference_mode(): h = s.hn.enc(torch.from_numpy(T))
        return h, torch.from_numpy(m), torch.from_numpy(cnt), kn
    def logp(s, h, m, cnt, own):
        """log-kans van gegeven verdelingen (n,52) bij wat de speler nu weet"""
        n = len(own); O = torch.from_numpy(own); M = m.expand(n, 52)
        with torch.inference_mode():
            X, left = HN.running(O, M, cnt.expand(n, 4)); lg, b, c = HN.hand_logits_hid(s.hn, h.expand(n, -1), X, left, M)
            return torch.zeros(n).index_add_(0, b, Fn.log_softmax(lg, -1).gather(1, O[b, c].long()[:, None])[:, 0]).numpy().astype(float)
    def begin(s, B, own, hands, played, viewer):
        """log-kans van verdelingen (n,52) volgens HandNet vlak na de uitkomst: alleen bieding, eigen hand, dummy en de eerste kaart"""
        h, m, cnt, _ = s.look(B, hands, played[:1], viewer); return s.logp(h, m, cnt, own)
    def weeg_mens(s, B, own, hands, played, pc, ps, viewer, wie):
        """log-gewicht tegen mensen. Een los model van hun bieding is er niet, dus dat deel (met de uitkomst) komt van HandNet;
        elke kaart daarna telt als kans op die kaart bij die hand."""
        x = s.begin(B, own, hands, played, viewer)
        if len(pc) > 1:
            rz = [r for r in (0, 1, 3) if r != B.rel(viewer)]; x = x + s.kbm * (s.wg.kaart(B, own, pc, ps, rz) - s.wg.kaart(B, own, pc[:1], ps[:1], rz))
        return x + (s.lz.corr(B, own, pc, ps, wie) if wie else 0)
    def weeg(s, B, own, h, m, cnt, pc, ps, viewer, wie):
        """log-gewicht van verdelingen volgens Bayes (weger.py), gedeeld door de trekkans van HandNet"""
        rz = [r for r in ((0, 1, 3) if pc else (0, 1, 2, 3)) if r != B.rel(viewer)]; x = s.kt * s.wg.kaart(B, own, pc, ps, rz) + (s.wg.bod(B, own, rz) if B.system == 'ben' else 0)
        return x + (s.lz.corr(B, own, pc, ps, wie) if wie else 0)
    def deals_bayes(s, B, hands, played, viewer, n):
        """Voorraad van HandNet-trekkingen met Bayes-gewichten; voor het rekenwerk n ervan, met een vaste loting per verdeling
        (prioriteit gewicht / loting), zodat van kaart tot kaart zo veel mogelijk dezelfde verdelingen meedoen."""
        h, m, cnt, kn = s.look(B, hands, played, viewer); pc = [CI[c] for c in played]; ps = [SEATS.index(x) for x in s.R.history_seats(played, s.R.LHO[B.dec], B.trump)[0]]; wie = s.wie(B, viewer); f = (lambda own: s.weeg(B, own, h, m, cnt, pc, ps, viewer, wie)) if B.system == 'ben' else lambda own: s.weeg_mens(B, own, hands, played, pc, ps, viewer, wie)
        O, lb, u = np.zeros((0, 52), np.int8), np.zeros(0), np.zeros(0); pool = s.pool.get(viewer, {})
        if pool.get('key') == B.uid:
            O, lb, u = pool['own'], pool['lb'], pool['u']; ok = np.ones(len(O), bool)
            for c, r in kn.items(): ok &= O[:, c] == r
            ok &= mogelijk(O, m)                                       # ook wie een kleur niet kan hebben (renonce getoond) telt
            O, lb, u = O[ok], lb[ok], u[ok]
        R = 3 if n <= s.n else 5
        for ronde in range(R):
            if len(O):
                x = f(O); w = np.exp((x - x.max()) - (lb - lb.max())); w /= w.sum()      # doel gedeeld door waar de trekking vandaan kwam
                if 1 / np.sum(w ** 2) >= (1.5 if n <= s.n else 1.) * n or ronde == R - 1: break
            elif ronde == R - 1: break
            new, q = HN.sample(s.hn, h, m, cnt, s.trek if n <= s.n else 2 * s.trek, s.gen)
            for c, r in kn.items(): new[:, c] = r
            y = f(new); q = q.numpy().astype(float); v = np.exp(y - q - (y - q).max()); v *= v.sum() / np.sum(v ** 2)      # elk deel telt mee naar zijn effectieve omvang
            U = np.concatenate([O, new]); W = np.concatenate([w / np.sum(w ** 2), v]) if len(O) else v; F = np.concatenate([x, y]) if len(O) else y; uu = np.concatenate([u, s.rng.random(len(new)) + 1e-9])
            O, ix, inv = np.unique(U, axis=0, return_index=True, return_inverse=True); W = np.bincount(inv.ravel(), W); lb, u = F[ix] - np.log(W + 1e-300), uu[ix]
        ok = w > 1e-7 * w.max(); O, lb, u, w = O[ok], lb[ok], u[ok], w[ok] / w[ok].sum()
        s.pool[viewer] = dict(key=B.uid, own=O, lb=lb, u=u); s.info_ess = 1 / np.sum(w ** 2); s._gew = w
        if len(O) > n: q = w / u; j = np.argsort(-q)[:n]; tau = np.sort(q)[-n - 1]; O, w = O[j], np.maximum(w[j], tau); w /= w.sum()
        if s.bl and pc and viewer not in (B.dec, s.R.PARTNER[B.dec]): x = np.log(w + 1e-300) + s.wg.blunder(B, O, pc, s.bl); w = np.exp(x - x.max()); w /= w.sum()      # niet in de voorraad: anders telt het volgende keer dubbel
        return [{B.seat(r): [CARDS[c] for c in range(52) if o[c] == r] for r in range(4)} for o in O], w, h
    def deals(s, B, hands, played, viewer, n=None):
        if s.bayes and (B.system == 'ben' or s.bm): return s.deals_bayes(B, hands, played, viewer, n or s.n)
        return s.deals_hn(B, hands, played, viewer, n)
    def deals_hn(s, B, hands, played, viewer, n=None):
        """Verdelingen met gewicht. Wat van de vorige beurt nog past blijft staan en krijgt een nieuw gewicht (kans nu / kans toen);
        zakt het aantal dat meetelt onder driekwart van n, dan vult HandNet aan. Zo hoeven de kenmerken maar een keer."""
        n = n or s.n; h, m, cnt, kn = s.look(B, hands, played, viewer); key = B.uid; O = np.zeros((0, 52), np.int8); w = np.zeros(0)
        pool = s.pool.get(viewer, {}); wie = s.wie(B, viewer); pc = [CI[c] for c in played]; ps = [SEATS.index(x) for x in s.R.history_seats(played, s.R.LHO[B.dec], B.trump)[0]]
        corr = lambda own: s.lz.corr(B, own, pc, ps, wie) if wie else 0.0
        if pool.get('key') == key:
            O, w, old = pool['own'], pool['w'], pool['lp']; ok = np.ones(len(O), bool)
            for c, r in kn.items(): ok &= O[:, c] == r
            ok &= mogelijk(O, m)                                       # ook wie een kleur niet kan hebben (renonce getoond) telt
            O, w, old = O[ok], w[ok], old[ok]
            if len(O):
                lp = s.logp(h, m, cnt, O) + corr(O); w = np.log(w + 1e-300) + np.clip(lp - old, -30, 30); w = np.exp(w - w.max()); w /= w.sum()
                keep = w > .02 / n; O, w = O[keep], w[keep] / w[keep].sum()
        ess = 1 / np.sum(w ** 2) if len(w) else 0.0
        if ess < .75 * n:
            k = int(np.ceil(n - ess)); f = s.ruim if wie and pc else 1; new, _ = HN.sample(s.hn, h, m, cnt, k * f, s.gen)
            for c, r in kn.items(): new[:, c] = r
            wn = np.ones(k)
            if f > 1:                                                  # ruim trekken, wegen naar de afspraken, k overhouden
                x = corr(new); x = np.exp(x - x.max()); j = s.rng.choice(len(new), k, p=x / x.sum()); new = new[j]
            O = np.concatenate([O, new]); w = np.concatenate([w * ess, wn]); u, inv = np.unique(O, axis=0, return_inverse=True); w = np.bincount(inv.ravel(), w); w /= w.sum(); O = u
        s.pool[viewer] = dict(key=key, own=O, w=w, lp=s.logp(h, m, cnt, O) + corr(O))
        return [{B.seat(r): [CARDS[c] for c in range(52) if o[c] == r] for r in range(4)} for o in O], w, h
    # -------------------------------------------------------------- kiezen
    def utility(s, B, T, w):
        """T (kaarten, verdelingen, 14) -> verwachte IMP's (of matchpunten) voor de leider per kaart"""
        if B.scoring[:1].upper() == 'M' or B.scoring[:1].upper() == 'B':
            tot = np.einsum('cnt,n->nt', T, w * 0 + 1) / len(T); cum = np.cumsum(tot, -1) - tot / 2; return 10 * np.einsum('cnt,nt,n->c', T, cum, w)
        mean = np.einsum('cnt,n->t', T, w) / len(T); datum = float(mean @ B.pts); return np.einsum('cnt,t,n->c', T, imps(B.pts - datum), w)
    def value(s, B, T, dd, w, g=None, D=None):
        """Vkaart en double dummy samen, elk in IMP's; samen kiezen ze beter dan los (bank van 1.147 beslissingen)"""
        U = s.utility(B, T, w)
        if D is None: D = np.eye(14)[np.clip(dd, 0, 13).astype(int)]
        else: dd = D @ np.arange(14.)
        g = s.dd if g is None else g; return (U + g * s.utility(B, D, w)) / (1 + g) + (s.slag * (T @ np.arange(14.) + g * dd) @ w / (1 + g) if s.slag else 0)
    def kijk(s, B, lay, w, played, viewer, reps, U, DD, T, sign, info):
        """eerlijk vooruitkijken (vooruit.py) op beslissingen die ertoe doen; telt gk keer mee naast de rest. De afgewezen kaarten houden hun achterstand."""
        v = sign * U; j = [k for k in np.argsort(-v) if v[k] >= v.max() - s.marge][:4]; d = sign * DD; b = j[0]
        if len(j) < 2 or len(played) >= 44 or w @ (d.max(0) - d[b]) < 1e-6: return U
        datum = float((np.einsum('cnt,n->t', T, w) / len(T)) @ B.pts); nut = sign * imps(B.pts - datum).astype(float); x = s.vu.waarde(B, lay, w, [CI[c] for c in played], viewer, [CI[reps[k]] for k in j], nut)
        info['kijk'] = {reps[k]: (float(v[k]), float(x[i])) for i, k in enumerate(j)}; info['nop'] = s.vu.nop; v = v.copy(); y = v[j]; v[j] = (y + s.gk * (x - x.mean() + y.mean())) / (1 + s.gk); rest = [k for k in range(len(v)) if k not in j]; v[rest] = np.minimum(v[rest], v[j].min() - 1e-3); return sign * v
    def plan_deel(s, B, lay, w, played, reps, U, DD, info):
        """de leider weegt zijn beste kaarten opnieuw met een compleet plan per kaart (plan.py), op de plan zwaarste verdelingen"""
        j = [k for k in np.argsort(-U) if U[k] >= U.max() - s.marge][:8 if s.pl.vers else 4]
        if len(j) < 2 or not s.plan_van <= len(played) <= s.plan_eind or (s.plan_sa and B.strain != 'N'): return U      # plan_van: vanaf zoveel gespeelde kaarten; plan_sa: alleen in SA
        t0 = time.time(); i = np.argsort(-w, kind='stable')[:s.plan]; v = w[i] / w[i].sum(); datum = float(B.pts[DD[:, i].astype(int)].mean(0) @ v); nut = imps(B.pts - datum).astype(float) + s.slag * np.arange(14.)
        x = s.pl.waarde(B, [lay[k] for k in i], v, [CI[c] for c in played], [CI[reps[k]] for k in j], nut); y = U[j]; U = U.copy(); U[j] = (y + s.plan_gew * (x - x.mean() + y.mean())) / (1 + s.plan_gew); rest = [k for k in range(len(U)) if k not in j]; U[rest] = np.minimum(U[rest], U[j].min() - 1e-3)
        info['plan'] = {reps[k]: (round(float(a), 3), round(float(b), 3)) for k, a, b in zip(j, y, x)}; info['plan_s'] = round(time.time() - t0, 2); return U
    def kijk_deel(s, B, lay, w, played, viewer, reps, U, DD, sign, info):
        """vooruitkijken alleen als een tegenspeler in SA voorspeelt, op de kijk_sa zwaarste verdelingen; los van kap en poort"""
        if s.plan and sign > 0: return s.plan_deel(B, lay, w, played, reps, U, DD, info)
        if not s.kijk_sa or not info.get('voor') or B.strain != 'N' or len(played) < 4: return U
        j = np.argsort(-w, kind='stable')[:int(s.kijk_sa)]; D = DD[:, j]; return s.kijk(B, [lay[i] for i in j], w[j] / w[j].sum(), played, viewer, reps, U, D, np.eye(14)[np.clip(D, 0, 13).astype(int)], sign, info)
    def choose(s, B, sign, groups, U, h, info, lam=None):
        lam = (s.lam_voor if s.lam_voor is not None and info.get('voor') else s.lam) if lam is None else lam      # lam_voor: het menselijk oordeel als een tegenspeler voorspeelt
        with torch.inference_mode(): lp = Fn.log_softmax(s.hn.pol(h)[0, [CI[c] for g in groups for c in g]].float(), 0).numpy()
        k = 0; best = None; rows = []
        for g, u in zip(groups, U):
            q = lp[k:k + len(g)]; k += len(g); i = int(np.argmax(q)); hum = float(np.log(np.exp(q).sum())); v = sign * u + lam * max(hum, -6.0)
            rows.append(dict(card=g[i], cards=g, value=round(float(sign * u), 3), human=round(float(np.exp(hum)), 3), total=float(v)))
        rows.sort(key=lambda r: -r['total'])
        if s.bijna and len(rows) > 1: j = max((k for k, r in enumerate(rows) if rows[0]['total'] - r['total'] <= s.bijna), key=lambda k: (rows[k]['human'], -k)); rows.insert(0, rows.pop(j))
        if sign > 0 and s.lijn and s.door:                             # het plan van de vorige slagen blijft staan zolang het vrijwel niets kost
            j = next((k for k, r in enumerate(rows) if r['card'][0] == s.lijn and rows[0]['total'] - r['total'] <= s.door), 0)
            if j: info['door'] = (rows[0]['card'], rows[j]['card']); rows.insert(0, rows.pop(j))
        if sign > 0 and s.mir and s.spiegel:
            from .spiegel import verraad
            K = [(k, c) for k, r in enumerate(rows) if rows[0]['total'] - r['total'] <= s.spiegel for c in r['cards']]
            if len(K) > 1:
                x = verraad(s, B, *s.mir, [c for _, c in K]); j, c = K[int(np.argmin(x))]; info['spiegel'] = (rows[0]['card'], c, round(float(x[[k[1] for k in K].index(rows[0]['card'])] - x.min()), 2)); rows.insert(0, rows.pop(j)); rows[0]['card'] = c
        info.update(options=rows); return rows[0]['card'], info
    def signaal(s, B, c, info, hands, played, mover):
        """Een tegenspeler kiest uit kaarten van dezelfde kleur die vrijwel evenveel waard zijn de afgesproken kaart."""
        if not s.sig or s.sig['wij'] != 'xavier' or SEATS.index(mover) % 2 == B.di % 2: return c
        rows = info['options']; best = rows[0]; pc = [CI[x] for x in played]; weg = set(pc); wint = s.slaat(B, played)
        led = played[len(played) // 4 * 4][0] if len(played) % 4 else None; vrij = s.afg > 0 and led not in (None, c[0]) and c[0] != B.trump      # afgooien: ook de kleur volgens afspraak, met een eigen marge
        ks = [x for r in rows if best['total'] - r['total'] <= s.tol for x in r['cards'] if (x[0] == c[0] or (vrij and x[0] != B.trump and best['total'] - r['total'] <= s.afg)) and (len(played) % 4 == 0 or wint(x) == wint(c)) and abs(s.sl.get(r['cards'][0], 0) - s.sl.get(best['cards'][0], 0)) <= s.tol_sl]
        du = s.R.PARTNER[B.dec]; hand = [CI[x] for x in hands[mover] if CI[x] not in weg]; dum = [CI[x] for x in hands.get(du, []) if CI[x] not in weg]
        k, reden = s.AF.kies(B, SEATS.index(mover), hand, dum, pc, [CI[x] for x in set(ks) | {c}]); info['signaal'] = (reden, len(set(ks)), CARDS[k]); return CARDS[k]
    def slaat(s, B, played):
        """functie: wint deze kaart de slag tot nu toe?"""
        tr = played[len(played) // 4 * 4:]
        if not tr or len(played) % 4 == 0: return lambda c: True
        st = lambda c: (c[0] == B.trump, c[0] == tr[0][0], -RK.index(c[1])); b = max(st(x) for x in tr); return lambda c: st(c) > b
    def features(s, B, lay, viewer_hands):
        from rdd import vkaart as VK
        if B.cons is None: B.cons = api._auction_cons(B.calls, B.dealer) or {}
        sp = dict(hands={x: '' for x in SEATS}, declarer=B.dec, contract=f'{B.level}{B.strain}', dbl=B.dbl, vul=B.vul, scoring=B.scoring, dealer=B.dealer, auction=None, played=[], constraints=None)
        orig = s.R.static_features; s.R.static_features = VK.static_features(orig, None, B.cons or None)
        try:
            with contextlib.redirect_stdout(io.StringIO()): return FP.deal_features(s.R, lay, sp, B.strain, s.lab, repr((B.calls, B.dealer, B.vul, B.scoring, LV.CURRENT, hash(B.uid))))
        finally: s.R.static_features = orig
    def tempo(s, B):
        if s.snelt: s.nv, s.kap, s.trek = s.vol if B.strain == 'N' else (80, 12, 192)
    def card(s, B, hands, played, viewer=None):
        if not s.beeld: return s.kaart(B, hands, played, viewer)
        from .beeld import beeld, tekst
        s.laat = None; c, info = s.kaart(B, hands, played, viewer); mv = s.R.history_seats(played, s.R.LHO[B.dec], B.trump)[2]; v = viewer or (B.dec if mv == s.R.PARTNER[B.dec] else mv)
        if s.laat is None: return c, info                              # maar een kaart mogelijk: niets gewogen, het beeld blijft staan
        k = (B.dealer, tuple(B.calls), v, tuple(sorted(hands[v]))); wie, n, oud = s.beelden.get(v, (None, 0, None)); b = beeld(B, {x: hands[x] for x in {v, s.R.PARTNER[B.dec]}}, played, v, *s.laat, oud if wie == k and n < len(played) else None, getattr(B, 'getoond', None)); s.beelden[v] = (k, len(played), b); return c, dict(info, beeld=tekst(b))
    def kaart(s, B, hands, played, viewer=None):
        """hands: {zetel: lijst kaarten} van wie beslist en de dummy (hele handen van 13)"""
        s.tempo(B)
        t0 = time.time(); R = s.R; seats, winners, mover = R.history_seats(played, R.LHO[B.dec], B.trump); du = R.PARTNER[B.dec]; viewer = B.dec if mover == du else mover
        side = {B.dec, du}; hands = {x: hands[x] for x in {viewer, du}}; p = len(played); left = [c for c in hands[mover] if c not in played]
        if p % 4: left = [c for c in left if c[0] == played[p // 4 * 4][0]] or left
        gr = O.equivalent_groups(left, played[:p // 4 * 4] if s.gelijk else played); info = dict(mover=mover, voor=p % 4 == 0 and mover not in side); s.mir = s.lijn = None; kijkt = s.spiegel and mover == B.dec and p < 44
        if s.door and mover in side and p % 4 == 0: from .spiegel import lijn; s.lijn = lijn(s, B, hands, played, seats)
        if len(gr) == 1:
            if len(left) == 1: return left[0], dict(info, seconds=0.0)
            h = s.look(B, hands, played, viewer)[0]; s.sl = {}
            if kijkt: l_, w_, h = s.deals(B, hands, played, viewer); s.mir = (l_, w_, played)
            c, info = s.choose(B, 1, gr, [0.0], h, info); c = s.signaal(B, c, info, hands, played, mover); return c, dict(info, seconds=time.time() - t0)
        s.meer = 1
        if (s.tel or s.telt) and mover in side and 4 <= p < 24:
            from .tellen import spannend
            if spannend(B, hands, played, sum(x in side for x in winners)): s.meer = (s.tel if B.strain == 'N' else s.telt) or 1
        lay, w, h = s.deals(B, hands, played, viewer)
        if s.nv and p < 48:                                            # twee trappen: alleen als de keuze ertoe doet, veel meer verdelingen
            r = dds.solve([FP._position(R, d, B.dec, B.strain, B.trump, played) for d in lay]); V = np.array([[x[g[0]] for x in r] for g in gr], float); k = int(np.argmax(V @ w)); los = float((V.max(0) - V[k]) @ w); info['los'] = round(los, 4)
            if los > 1e-3: lay, w, h = s.deals(B, hands, played, viewer, s.nv * s.meer)
            elif len(lay) > s.nk and not (s.plan and mover in side): j = np.sort(np.argsort(-w * (1 + 1e-9 * np.arange(len(w))))[:s.nk]); lay, w = [lay[i] for i in j], w[j] / w[j].sum()
        if kijkt: s.mir = (lay, w, played)
        s.laat = (lay, w)
        if s.kap and s.vk and not s.kijk_alles and (len(lay) > s.kap or s.poort or s.etiket) and s.kapv <= p < 51: return s.kaart_kap(B, lay, w, h, hands, played, viewer, mover, gr, left, info, t0)
        N = len(lay)
        if s.vk: S, C, *_, own, _ = s.features(B, lay, hands)
        won = sum(x in side for x in winners); k = len(winners); rem = 13 - k; rel = {x: B.rel(x) for x in SEATS}; sign = 1 if mover in side else -1
        reps = [g[0] for g in gr]; XS, XC, DD = [], [], []
        got = dds.solve([FP._position(R, d, B.dec, B.strain, B.trump, played + [c]) for c in reps for d in lay]) if s.vk and 4 <= p < 51 else None
        now = s.terug(B, got, N, reps, played, mover, rem) if got else dds.solve([FP._position(R, d, B.dec, B.strain, B.trump, played) for d in lay])
        for c in reps:
            dd = np.array([won + (r[c] if mover in side else rem - r[c]) for r in now], float); DD.append(dd)
            if not s.vk: continue                                      # vk=0: alleen double dummy, zonder Vkaart (rekent ongeveer drie keer zo snel)
            h2 = played + [c]; _, w2, mv2 = R.history_seats(h2, R.LHO[B.dec], B.trump)
            xs, xc = R.state_inputs(S, C, own, h2, dd, B.need, sum(x in side for x in w2), rel[mv2]); XS.append(xs); XC.append(xc)
        if p == 51 or not s.vk: P = np.zeros((len(reps) * N, 7)); P[:, 3] = 1
        else:
            with torch.inference_mode(): res, _ = vk4.call(s.net, torch.cat(XS), torch.cat(XC), vk4.cost_rows(got, R.CI) if got else None)
            P = Fn.softmax(res.float(), -1).numpy()
        T = np.stack([api._tdists(P[i * N:(i + 1) * N], DD[i].astype(int)) for i in range(len(reps))])
        U = s.value(B, T, np.stack(DD), w); need = B.need; info.update(n=N, DD=np.stack(DD).astype(np.int8), p_make=[round(float(w @ T[i][:, need:].sum(1)), 3) for i in range(len(reps))], reps=reps, dd_make=[round(float(w @ (DD[i] >= need)), 3) for i in range(len(reps))])
        if s.kijk_alles: U = s.kijk(B, lay, w, played, viewer, reps, U, np.stack(DD), T, sign, info)
        else: U = s.kijk_deel(B, lay, w, played, viewer, reps, U, np.stack(DD), sign, info)
        s.sl = {r: float(w @ (x + (P[i * N:(i + 1) * N] @ np.arange(-3, 4)) * .5)) for i, (r, x) in enumerate(zip(reps, DD))}; c, info = s.choose(B, sign, gr, U, h, info); c = s.signaal(B, c, info, hands, played, mover); return c, dict(info, seconds=round(time.time() - t0, 2))
    def kaart_kap(s, B, lay, w, h, hands, played, viewer, mover, gr, left, info, t0):
        """als het vervolg van card, met Vkaart op alleen de kap zwaarste verdelingen (kap > 0): double dummy oordeelt over alle verdelingen,
        en Vkaart telt mee als verschil met double dummy op dezelfde kap verdelingen. Zo valt het toeval van die paar verdelingen grotendeels weg."""
        R = s.R; seats, winners, _ = R.history_seats(played, R.LHO[B.dec], B.trump); du = R.PARTNER[B.dec]; side = {B.dec, du}; sign = 1 if mover in side else -1; p = len(played); won = sum(x in side for x in winners); rem = 13 - len(winners); rel = {x: B.rel(x) for x in SEATS}; reps = [g[0] for g in gr]; m = min(s.kap * min(s.meer, 2), len(lay))
        now = dds.solve([FP._position(R, d, B.dec, B.strain, B.trump, played) for d in lay]); DD = np.array([[won + (r[c] if mover in side else rem - r[c]) for r in now] for c in reps], float)
        E = np.eye(14)[np.clip(DD, 0, 13).astype(int)]; oordeel = lambda X, v: s.utility(B, X, v) + s.slag * ((X @ np.arange(14.)) @ v); UD = oordeel(E, w); x = None
        if s.poort or s.etiket:                                        # poort.py: is Vkaart het rekenen waard?
            from .poort import kenmerken
            with torch.inference_mode(): lp = Fn.log_softmax(s.hn.pol(h)[0, [CI[c] for g in gr for c in g]].float(), 0).numpy()
            q = np.split(np.exp(lp), np.cumsum([len(g) for g in gr])[:-1]); hum = [float(y.sum()) for y in q]; x = kenmerken(B, p, sign, gr, DD, w, UD, hum, s.__dict__.get('info_ess', 0.))
            if s.pt and s.pt.winst(x) < s.poort:
                info.update(n=len(lay), kap=0, DD=DD.astype(np.int8), reps=reps, dd_make=[round(float(w @ (d >= B.need)), 3) for d in DD]); info['p_make'] = info['dd_make']
                s.sl = {r: float(w @ DD[i]) for i, r in enumerate(reps)}; UD = s.kijk_deel(B, lay, w, played, viewer, reps, UD, DD, sign, info); c, info = s.choose(B, sign, gr, UD, h, info); c = s.signaal(B, c, info, hands, played, mover); return c, dict(info, seconds=round(time.time() - t0, 2))
        j = np.argsort(-w, kind='stable')[:m]; wj = w[j] / w[j].sum(); sub = [lay[i] for i in j]; Dj = DD[:, j]; S, C, *_, own, _ = s.features(B, sub, hands)
        got = dds.solve([FP._position(R, d, B.dec, B.strain, B.trump, played + [c]) for c in reps for d in sub]) if p >= 4 else None; XS, XC = [], []
        for i, c in enumerate(reps): h2 = played + [c]; _, w2, mv2 = R.history_seats(h2, R.LHO[B.dec], B.trump); xs, xc = R.state_inputs(S, C, own, h2, Dj[i], B.need, sum(x in side for x in w2), rel[mv2]); XS.append(xs); XC.append(xc)
        with torch.inference_mode(): res, _ = vk4.call(s.net, torch.cat(XS), torch.cat(XC), vk4.cost_rows(got, R.CI) if got else None)
        P = Fn.softmax(res.float(), -1).numpy(); T = np.stack([api._tdists(P[i * m:(i + 1) * m], Dj[i].astype(int)) for i in range(len(reps))]); Ej = np.eye(14)[np.clip(Dj, 0, 13).astype(int)]
        U = UD + (oordeel(T, wj) - oordeel(Ej, wj)) / (1 + s.dd)
        if s.etiket:                                                   # wat had Vkaart uitgemaakt? (IMP's volgens het volle oordeel)
            z = s.lam * np.maximum(np.log(np.maximum(hum, 1e-12)), -6.); a, b = int(np.argmax(sign * UD + z)), int(np.argmax(sign * U + z)); info['etiket'] = (x.tolist(), float((sign * U + z)[b] - (sign * U + z)[a]), int(a != b))
        U = s.kijk_deel(B, lay, w, played, viewer, reps, U, DD, sign, info)
        info.update(n=len(lay), kap=m, DD=DD.astype(np.int8), p_make=[round(float(wj @ t[:, B.need:].sum(1)), 3) for t in T], reps=reps, dd_make=[round(float(w @ (d >= B.need)), 3) for d in DD])
        s.sl = {r: float(w @ DD[i] + wj @ (P[i * m:(i + 1) * m] @ np.arange(-3, 4)) * .5) for i, r in enumerate(reps)}; c, info = s.choose(B, sign, gr, U, h, info); c = s.signaal(B, c, info, hands, played, mover); return c, dict(info, seconds=round(time.time() - t0, 2))
    def terug(s, B, got, N, reps, played, mover, rem):
        """slagen per kaart voor de kant aan zet, uit de standen na elke kaart (scheelt een keer oplossen)"""
        out = [{} for _ in range(N)]; z = SEATS.index(mover) % 2
        for i, c in enumerate(reps):
            _, w2, mv = s.R.history_seats(played + [c], s.R.LHO[B.dec], B.trump); vol = len(played) % 4 == 3
            for j in range(N):
                m = max(got[i * N + j].values()); wij = SEATS.index(mv) % 2 == z; out[j][c] = int(vol and wij) + (m if wij else rem - int(vol) - m)
        return out
    def gok(s, T, dd, gr, hand):
        """SA-uitkomst: een lage kaart uit een kleur met H, V of B als hoogste laat de leider raden waar de honneurs zitten; double dummy raadt hij
        altijd goed. Zo'n uitkomst krijgt bon_sa slag tegoed (Ben-leiders: +.8 slag boven double dummy tegen +.2 bij andere, 101 SA-spellen)."""
        D = np.eye(14)[np.clip(dd, 0, 13).astype(int)]; T = T.astype(float).copy(); b = s.bon_sa
        for i, g in enumerate(gr):
            k = sorted((RK.index(c[1]) for c in hand if c[0] == g[0][0])); los = len(k) >= 3 and k[0] in (1, 2, 3)
            if los and RK.index(g[0][1]) >= 5:
                for X in (T, D): Y = X[i].copy(); X[i] = (1 - b) * Y; X[i, :, :-1] += b * Y[:, 1:]; X[i, :, 0] += b * Y[:, 0]
        return T, D
    def lead(s, B, hand, viewer=None):
        s.tempo(B); s.mir = s.lijn = None
        if s.startben and s.dwang: assert s.dwang in hand; return s.dwang, dict(mover=s.R.LHO[B.dec], n=0, seconds=0.)
        t0 = time.time(); R = s.R; lho = R.LHO[B.dec]; lay, w, h = s.deals(B, {lho: hand}, [], lho, s.nlead or None); N = len(lay)
        if B.cons is None: B.cons = api._auction_cons(B.calls, B.dealer) or {}
        cases = [dict(hands={x: DL.hand_str(d[x]) if hasattr(DL, 'hand_str') else pbn(d[x]) for x in SEATS}, level=B.level, strain=B.strain, dbl=B.dbl, declarer=B.dec, vul=DL.vul_code(B.vul), scoring=DL.scoring_code(B.scoring), auction=None, dealer=None, constraints=B.cons or None) for d in lay]
        with contextlib.redirect_stdout(io.StringIO()):
            df = api.make_rows(cases); P, Le, Q, held, ddl = s.m0.run(df, after='all')
        gr = O.equivalent_groups(sorted(hand, key=lambda c: CI[c]), []); T = []
        for g in gr: j = CI[g[0]]; T.append(api._tdists(Q[:, j], ddl[:, j].astype(int)))
        T = np.stack(T); dd = np.stack([ddl[:, CI[g[0]]] for g in gr]); D = None
        if s.bon_sa and B.strain == 'N': T, D = s.gok(T, dd, gr, hand)
        U = s.value(B, T, dd, w, s.dd_lead, D=D); info = dict(mover=lho, n=N, DD=np.stack([ddl[:, CI[g[0]]] for g in gr]).astype(np.int8), reps=[g[0] for g in gr], p_make=[round(float(w @ t[:, B.need:].sum(1)), 3) for t in T])
        s.sl = {}; c, info = s.choose(B, -1, gr, U, h, info, s.lam_lead); c = s.signaal(B, c, info, {lho: hand}, [], lho); return c, dict(info, seconds=round(time.time() - t0, 2))
def pbn(cards): return '.'.join(''.join(sorted((c[1] for c in cards if c[0] == s), key=RK.index)) for s in SU)
def cards_of(h): return [s + r for s, x in zip(SU, h.split('.')) for r in x]
