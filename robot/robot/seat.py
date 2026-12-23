"""De robot op de stoelen waar Ben anders de kaarten kiest. Ben blijft bieden; uitkomst, leiderspel en tegenspel komen van
Player. Werkt in alles wat game.Driver van Ben gebruikt: de webtafel (web.py) en losse spellen."""
import asyncio
from .player import Board, cards_of, CARDS, CI, SEATS
def install(game, human, player, verbose=False):
    """game en human zijn de modules van Ben; daarna speelt elke niet-menselijke stoel met player"""
    from objects import Card, CardResp
    cur = {}
    def resp(c, info):
        if verbose: print('robot', c, info.get('seconds'), [(r['card'], r['value']) for r in info.get('options', [])][:4])
        return CardResp(card=Card.from_code(CI[c]), candidates=[], samples=[], shape=-1, hcp=-1, quality=None, who='Vkaart', claim=-1)
    def board(auction, dealer, vns, vew, mp):
        calls = [c for c in auction if c != 'PAD_START']; k = (tuple(calls), dealer, vns, vew, mp, cur.get('deal'))
        if cur.get('key') != k: cur.update(key=k, board=Board(SEATS[dealer], 'both' if vns and vew else 'NS' if vns else 'EW' if vew else 'none', calls, 'MP' if mp else 'IMPs', 'ben')); cur['board'].mensen = {i for i, x in enumerate(getattr(cur.get('driver'), 'human', [])) if x}
        return cur['board']
    class Seat(human.HumanCardPlayer):
        def __init__(s, models, player_i, hand, public, contract, vuln, *_):
            super().__init__(models, player_i, hand, public, contract, vuln, None); d = cur['driver']; s.B = board(d.auction, d.dealer_i, d.vuln_ns, d.vuln_ew, bool(models.matchpoint)); s.a, s.b = cards_of(hand), cards_of(public)
        async def get_card_input(s): return None                     # laatste slag: er is maar een kaart
        async def async_play_card(s, trick_i, leader_i, current_trick52, tricks52, *_):
            rel = (s.player_i + 1) % 4; B = s.B; me = B.seat(rel); dummy = B.seat(2); played = [CARDS[c] for t in tricks52 for c in t] + [CARDS[c] for c in current_trick52]
            hands = {B.dec: s.b, dummy: s.a} if rel == 2 else {me: s.a, dummy: s.b}
            return resp(*await asyncio.to_thread(player.card, B, hands, played))
    class Lead:
        def __init__(s, vuln, hand, models, sampler, seat, dealer, *_): s.x = (vuln, hand, models, dealer)
        async def async_opening_lead(s, auction, aceking):
            v, h, m, d = s.x; return resp(*await asyncio.to_thread(player.lead, board(auction, d, v[0], v[1], bool(m.matchpoint)), cards_of(h)))
    game.AsyncCardPlayer, game.AsyncBotLead = Seat, Lead; run = game.Driver.run
    async def _run(s, t): cur.update(driver=s, deal=s.deal_str, key=None); return await run(s, t)
    game.Driver.run = _run
