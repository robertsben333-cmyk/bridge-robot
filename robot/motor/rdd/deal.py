"""Input parsing: deals, contracts, auctions, vulnerability and scoring, into the conventions of the training data.

Training rows come from vugraph_pipeline.py, so this module mirrors it:
  deal_pbn   'S:' followed by the hands of S, W, N, E (LIN order), suits S.H.D.C, ranks AKQJT98765432
  lead_dd    'SA:9 SK:9 ...' declarer's DD tricks after each card the opening leader holds
  hold_X     declaring side's holding per suit, honours AKQJT98 kept, 7..2 as x, longer hand first
"""
import re

SEATS = 'NESW'
LIN_ORDER = ['S', 'W', 'N', 'E']
SUITS = 'SHDC'
RANKS = 'AKQJT98765432'
HON8 = 'AKQJT98'
PARTNER = {'N': 'S', 'S': 'N', 'E': 'W', 'W': 'E'}
LHO = {'N': 'E', 'E': 'S', 'S': 'W', 'W': 'N'}
RHO = {'N': 'W', 'W': 'S', 'S': 'E', 'E': 'N'}

VUL_CODE = {'none': 'o', '-': 'o', 'o': 'o', '0': 'o', 'love': 'o', 'ns': 'n', 'n': 'n', 'ew': 'e', 'e': 'e',
            'both': 'b', 'all': 'b', 'b': 'b'}
SCORING_CODE = {'imps': 'I', 'imp': 'I', 'i': 'I', 'mp': 'P', 'mps': 'P', 'matchpoints': 'P', 'p': 'P',
                'bam': 'B', 'board-a-match': 'B', 'b': 'B'}


class InputError(ValueError):
    pass


def norm_hand(h):
    """'AK52.QJ3.T98.A4' (10 allowed for T, '-' or empty for a void) -> canonical suit strings in rank order."""
    h = str(h).strip().upper().replace('10', 'T')
    parts = h.split('.')
    if len(parts) != 4:
        raise InputError(f"hand '{h}' needs four suits separated by dots (S.H.D.C)")
    out = []
    for p in parts:
        p = p.replace('-', '').replace(' ', '')
        if any(c not in RANKS for c in p) or len(set(p)) != len(p):
            raise InputError(f"hand '{h}': suit '{p}' has an unknown or repeated card")
        out.append(''.join(r for r in RANKS if r in p))
    return '.'.join(out)


def hand_cards(h):
    return [s + r for s, part in zip(SUITS, h.split('.')) for r in part]


def parse_pbn(pbn):
    """'N:h1 h2 h3 h4' with the first seat any of NESW -> {seat: hand}."""
    pbn = str(pbn).strip()
    m = re.match(r'^([NESWnesw])\s*:\s*(.+)$', pbn)
    if not m:
        raise InputError("PBN deal must look like 'N:AK52.QJ3.T98.A4 ... ... ...'")
    hands = m.group(2).split()
    if len(hands) != 4:
        raise InputError('PBN deal needs four hands')
    first = SEATS.index(m.group(1).upper())
    return {SEATS[(first + i) % 4]: norm_hand(h) for i, h in enumerate(hands)}


def check_hands(hands, full=True):
    seen = []
    for s, h in hands.items():
        c = hand_cards(h)
        if len(c) != 13:
            raise InputError(f'{s} has {len(c)} cards, not 13')
        seen += c
    if len(set(seen)) != len(seen):
        dup = sorted({c for c in seen if seen.count(c) > 1})
        raise InputError('cards in more than one hand: ' + ' '.join(dup))
    if full and len(seen) != 52:
        raise InputError('a full deal needs four hands')


def deal_hands(deal):
    """A deal as PBN string or {seat: hand} -> validated {seat: hand} for all four seats."""
    hands = parse_pbn(deal) if isinstance(deal, str) else {k.upper(): norm_hand(v) for k, v in deal.items()}
    if set(hands) != set(SEATS):
        raise InputError('a deal needs the hands of N, E, S and W')
    check_hands(hands)
    return hands


def to_pbn_lin(hands):
    """{seat: hand} -> the pipeline's deal_pbn ('S:' then S, W, N, E)."""
    return 'S:' + ' '.join(hands[s] for s in LIN_ORDER)


def to_pbn_n(hands):
    """{seat: hand} -> 'N:' PBN for endplay."""
    return 'N:' + ' '.join(hands[s] for s in SEATS)


def parse_contract(c):
    """'4S', '3NT', '4HX', '6NXX', '4♠' -> (level, strain, dbl)."""
    c = str(c).strip().upper().replace(' ', '')
    c = c.replace('♠', 'S').replace('♥', 'H').replace('♦', 'D').replace('♣', 'C').replace('SA', 'N').replace('NT', 'N')
    m = re.match(r'^([1-7])([SHDCN])(X{0,2})$', c)
    if not m:
        raise InputError(f"contract '{c}' not understood (examples: 4S, 3NT, 4HX)")
    return int(m.group(1)), m.group(2), len(m.group(3))


def parse_seat(s, what='declarer'):
    s = str(s).strip().upper()[:1]
    if s not in SEATS:
        raise InputError(f'{what} must be one of N, E, S, W')
    return s


def vul_code(v):
    k = str(v).strip().lower().replace('/', '').replace(' ', '')
    if k not in VUL_CODE:
        raise InputError("vulnerability must be none, NS, EW or both")
    return VUL_CODE[k]


def scoring_code(s):
    k = str(s).strip().lower()
    if k not in SCORING_CODE:
        raise InputError('scoring must be IMPs, MP or BAM')
    return SCORING_CODE[k]


def norm_auction(auction):
    """Calls separated by spaces or dashes -> the pipeline's tokens: 1S 1N P D R. Three closing passes are added
    if missing (vugraph auctions in the training data end with them)."""
    if auction is None or not str(auction).strip():
        return None
    toks = re.split(r'[\s,\-]+', str(auction).strip().upper())
    out = []
    for t in toks:
        if not t:
            continue
        t = t.replace('NT', 'N').replace('SA', 'N').replace('♠', 'S').replace('♥', 'H').replace('♦', 'D').replace('♣', 'C')
        if t in ('P', 'PASS', 'PAS'): out.append('P')
        elif t in ('X', 'D', 'DBL', 'DOUBLE'): out.append('D')
        elif t in ('XX', 'R', 'RDBL', 'REDOUBLE'): out.append('R')
        elif re.match(r'^[1-7][SHDCN]$', t): out.append(t)
        else: raise InputError(f"call '{t}' not understood")
    bids = [i for i, t in enumerate(out) if t[0] in '1234567']
    if not bids:
        raise InputError('the auction has no bid')
    trailing = 0
    for t in reversed(out):
        if t == 'P': trailing += 1
        else: break
    if trailing < 3:
        out += ['P'] * (3 - trailing)
    return ' '.join(out)


def auction_contract(auction, dealer):
    """Final contract and declarer implied by an auction (for a consistency check)."""
    toks = auction.split(); last = None; dbl = 0; first_bidder = {}
    for k, t in enumerate(toks):
        seat = SEATS[(SEATS.index(dealer) + k) % 4]
        if t[0] in '1234567':
            last = (int(t[0]), t[1], seat); dbl = 0
            side = 'NS' if seat in 'NS' else 'EW'
            first_bidder.setdefault((side, t[1]), seat)
        elif t == 'D': dbl = 1
        elif t == 'R': dbl = 2
    if last is None:
        return None
    side = 'NS' if last[2] in 'NS' else 'EW'
    return last[0], last[1], dbl, first_bidder[(side, last[1])]


def suit_str(hand, si):
    ranks = hand.split('.')[si]
    return ''.join(x for x in HON8 if x in ranks) + 'x' * sum(1 for x in ranks if x not in HON8)


def holding_key(hands, declarer, si):
    a, b = suit_str(hands[declarer], si), suit_str(hands[PARTNER[declarer]], si)
    hi, lo = sorted([a, b], key=lambda x: (len(x), x), reverse=True)
    return f'{hi}/{lo}'


HCP = {'A': 4, 'K': 3, 'Q': 2, 'J': 1}


def hcp(hand):
    return sum(HCP.get(c, 0) for c in hand.replace('.', ''))


def norm_card(c):
    """'SA', 'S10', '♠A', 'sa' -> 'SA'."""
    c = str(c).strip().upper().replace('10', 'T').replace('♠', 'S').replace('♥', 'H').replace('♦', 'D').replace('♣', 'C')
    if len(c) != 2 or c[0] not in SUITS or c[1] not in RANKS:
        raise InputError(f"card '{c}' not understood (examples: SA, HT, D2)")
    return c
