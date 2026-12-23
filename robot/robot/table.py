"""Een tafel: Ben biedt (eigen voorkeur 'naive' of 'ref'), en per kant speelt Ben of de robot.

De robot krijgt alleen de eigen hand, de dummy (na de uitkomst), de bieding en de gespeelde kaarten; Ben speelt in zijn eigen
speellus (game.Driver), waar de robot op de plek van een menselijke speler zit."""
import asyncio, json, os, random, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.environ.get('ROBOTLAB_HOME'), os.path.join(HERE, '..', '..', 'robotlab')):
    if _p and os.path.isdir(os.path.join(_p, 'robotlab')) and _p not in sys.path: sys.path.append(os.path.abspath(_p))
from .player import Board, Player, cards_of, pbn, score, imps, SEATS, SU, RK, CI, CARDS, EXPECT
from robotlab.robots import ben_env, bid_worker
from robotlab.robots.play_worker import _FastAsyncio, trick_winners
VULS = ['none', 'NS', 'EW', 'both']; VB = [0, 1, 2, 3, 1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2]
def deal(seed):
    r = random.Random(seed); d = list(range(52)); r.shuffle(d); return [sorted(d[i * 13:i * 13 + 13]) for i in range(4)]
def load_ben(preset, out, home=None):
    rc = ben_env.RobotConfig(ben_env.find_ben(home), preset, out_dir=out); b = ben_env.load(rc); b.game.asyncio = _FastAsyncio(); return b
class Channel:
    def __init__(s): s.cards = []
    async def send(s, m):
        m = json.loads(m)
        if m.get('message') == 'card_played': s.cards.append((int(m['player']), ben_env.card_code(m['card'])))
class Factory:
    """maakt spelers voor de stoelen van de robot"""
    def __init__(s, base, human, table): s.base, s.human, s.table = base, human, table
    def create_human_cardplayer(s, models, player_i, hand, public, contract, vuln):
        p = s.human.HumanCardPlayer(models, player_i, hand, public, contract, vuln, None); t = s.table
        async def ask(): return t.robot_card(player_i)
        p.get_card_input = ask; return p
    def __getattr__(s, k): return getattr(s.base, k)
class Table:
    def __init__(s, ben, robot): s.ben, s.robot = ben, robot; s.log = []; s.sleutel = None; s.vast = []
    def zaai(s, p):
        """vast toeval per spel, tafel en kaart: dezelfde robot speelt een spel altijd hetzelfde, in welk proces ook"""
        if s.sleutel is not None: z = int(np.random.SeedSequence([*s.sleutel, p]).generate_state(1)[0]); s.robot.gen.manual_seed(z); s.robot.rng = np.random.default_rng(z)
    def schoon(s):
        """geen geheugen van een vorig spel"""
        if s.sleutel is not None and s.robot is not None:
            s.robot.pool = {}; EXPECT.clear()
    def beslis(s, B, hands, played):
        """kaart van de robot na de kaarten in played; alleen de toegestane handen gaan mee"""
        R = s.robot.R; who = R.history_seats(played, R.LHO[B.dec], B.trump)[2] if played else R.LHO[B.dec]; s.zaai(len(played)); H = lambda z: [CARDS[x] for x in hands[SEATS.index(z)]]
        if not played: c, info = s.robot.lead(B, H(who))
        else: du = R.PARTNER[B.dec]; v = B.dec if who == du else who; c, info = s.robot.card(B, {v: H(v), du: H(du)}, played)
        s.log.append((len(played), who, c, info)); return c
    def volg(s, hands, dealer, vul, calls, kaarten, leider, tot=52):
        """Loop een bewaard spel na en stop bij de eerste kaart die deze robot anders speelt: (bord, kaarten tot en met die kaart) of (bord, None)"""
        s.log = []; s.vast = []; s.schoon(); B = Board(SEATS[dealer], vul, calls, 'IMPs', 'ben'); R = s.robot.R; kant = {B.dec, R.PARTNER[B.dec]}; zet = R.history_seats(kaarten, R.LHO[B.dec], B.trump)[0]
        for p in range(tot):                                           # tot=1: alleen de uitkomst vergelijken
            if (zet[p] in kant) == leider:
                c = s.beslis(B, hands, kaarten[:p])
                if c != kaarten[p]: return B, kaarten[:p] + [c]
        return B, None
    def bid(s, hands, dealer, vul):
        v = (vul in ('NS', 'both'), vul in ('EW', 'both')); H = [ben_env.hand_pbn(h) for h in hands]
        return bid_worker.complete_auction(dealer, [], bid_worker.ben_robot(s.ben, H, dealer, v))
    def robot_card(s, player_i):
        """player_i t.o.v. de leider zoals Ben telt: 0 uitkomer, 1 dummy, 2 partner, 3 leider"""
        played = [CARDS[s.lead_code]] + [CARDS[c] for _, c in s.ch.cards]; p = len(played)
        if p < len(s.vast):                                            # naspelen: tot het eerste verschil liggen de kaarten vast
            if played != s.vast[:p]: raise RuntimeError('naspelen: Ben speelde een andere kaart dan toen')
            return CI[s.vast[p]]
        return CI[s.beslis(s.B, s.hands, played)]
    def play(s, hands, dealer, vul, calls, decl='ben', defence='ben', scoring='IMPs', na=None):
        """(slagen van de leider, [(zetel, kaart)]). Een vals gespeelde kaart is een fout, geen stille correctie."""
        s.hands = hands
        if na: s.B, s.vast = na                                        # vervolg op volg()
        else: s.log = []; s.vast = []; s.schoon(); s.B = Board(SEATS[dealer], vul, calls, scoring, 'ben')
        B = s.B; di = B.di; ld = (di + 1) % 4; v = (vul in ('NS', 'both'), vul in ('EW', 'both')); H = [ben_env.hand_pbn(h) for h in hands]; t0 = time.time()
        if defence == 'ben':
            with ben_env.quiet(): s.lead_code = s.ben.bot_lead(v, H[ld], ld, dealer).find_opening_lead(ben_env.padded(dealer, calls), {}).card.code()
        else: s.lead_code = CI[s.vast[0] if s.vast else s.beslis(B, hands, [])]
        s.ch = Channel(); d = s.ben.driver(s.ch); d.factory = Factory(d.factory, s.ben.human, s); d.human = [False] * 4; d.human_declare = True
        if decl != 'ben': d.human[di] = True
        if defence != 'ben': d.human[ld] = d.human[(di + 3) % 4] = True
        class C:
            async def confirm(_): return ''
        d.confirmer = C()
        with ben_env.quiet():
            d.set_deal(1, ' '.join(H), ben_env.ben_auction_str(dealer, v, calls), play_only=True); bc = s.ben.bidding.get_contract(d.auction); d.contract, d.strain_i, d.decl_i = bc, s.ben.bidding.get_strain_i(bc), s.ben.bidding.get_decl_i(bc)
            if d.decl_i != di: raise RuntimeError(f'leider: Ben {d.decl_i}, wij {di}')
            hum = list(d.human)
            async def last(): return None
            asyncio.run(d.play(bc, d.strain_i, d.decl_i, d.auction, s.lead_code, {'aceking': {}}))
        cards = [(ld, s.lead_code)] + s.ch.cards; s.check(hands, cards, B); w = trick_winners([(a, b, '') for a, b in cards], B.strain); return sum(x % 2 == di % 2 for x in w), cards, round(time.time() - t0, 1)
    @staticmethod
    def check(hands, cards, B):
        left = [set(h) for h in hands]
        if len(cards) != 52: raise RuntimeError(f'{len(cards)} kaarten gespeeld')
        for i, (s, c) in enumerate(cards):
            if c not in left[s]: raise RuntimeError('kaart niet in de hand')
            if i % 4 and c // 13 != cards[i // 4 * 4][1] // 13 and any(x // 13 == cards[i // 4 * 4][1] // 13 for x in left[s]): raise RuntimeError('verzaakt')
            left[s].discard(c)
