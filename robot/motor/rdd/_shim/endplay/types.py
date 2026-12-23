"""endplay.types stand-in: Player, Denom, Deal (only what rdd_play.py uses)."""
SEATS = 'NESW'
SUITS = 'SHDC'


class _Named:
    def __init__(self, name, letter):
        self.name, self.letter = name, letter

    def __repr__(self):
        return self.name


class Player:
    north, east, south, west = (_Named(n, n[0].upper()) for n in ('north', 'east', 'south', 'west'))


class Denom:
    spades, hearts, diamonds, clubs = (_Named(n, n[0].upper()) for n in ('spades', 'hearts', 'diamonds', 'clubs'))
    nt = _Named('nt', 'N')


class Card:
    """Card with endplay's attribute names: suit.name 'spades', rank.name 'RA' (rdd_play reads name[0] and name[-1])."""
    _SUIT = {'S': Denom.spades, 'H': Denom.hearts, 'D': Denom.diamonds, 'C': Denom.clubs}

    def __init__(self, code):
        self.code = code; self.suit = self._SUIT[code[0]]; self.rank = _Named('R' + code[1], code[1])

    def __repr__(self):
        return self.code


class Deal:
    """A full deal from a PBN string ('S:h h h h', clockwise from the first seat), the seat on lead (first), trump,
    and the cards played since then (play)."""

    def __init__(self, pbn):
        first, hands = pbn.strip().split(':', 1)
        k0 = SEATS.index(first.strip().upper())
        self.hands = {}
        for k, h in enumerate(hands.split()):
            self.hands[SEATS[(k0 + k) % 4]] = [s + r for s, part in zip(SUITS, h.split('.')) for r in part]
        self.first = Player.north; self.trump = Denom.nt; self.played = []

    def play(self, card):
        self.played.append(str(card).upper())

    def position(self):
        """Remaining cards per seat, seat that led the current trick and the cards of that trick (input of dds.solve)."""
        trump = self.trump.letter; leader = self.first.letter; trick = []
        for c in self.played:
            trick.append(c)
            if len(trick) == 4:
                led = trick[0][0]
                best = max(range(4), key=lambda q: (trick[q][0] == trump, trick[q][0] == led, -'AKQJT98765432'.index(trick[q][1])))
                leader = SEATS[(SEATS.index(leader) + best) % 4]; trick = []
        gone = set(self.played)
        remain = {s: [c for c in self.hands[s] if c not in gone] for s in SEATS}
        return dict(remain=remain, strain=trump, first=leader, trick=trick)
