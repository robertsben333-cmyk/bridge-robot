"""Sampling of hidden cards, the state of the play, and double / single dummy analysis of a decision.

Double dummy (DD): all four hands open, every player plays perfectly from here on.
Single dummy (SD): what the player to move can see (own hand, dummy after the opening lead, the cards played so far)
is fixed; the hidden cards are dealt again many times, consistent with the play (a player who showed out of a suit
has none left) and with the constraints per hand; every card is then scored double dummy on each deal.
"""
import time
import numpy as np

from . import deal as DL
from . import dds

SEATS, SUITS, RANKS = DL.SEATS, DL.SUITS, DL.RANKS
ALL = [s + r for s in SUITS for r in RANKS]
SUIT_OF = {c: SUITS.index(c[0]) for c in ALL}
PTS = {c: DL.HCP.get(c[1], 0) for c in ALL}


# ------------------------------------------------------------------ sampling
from . import constraints as CON


def parse_constraints(constraints):
    return CON.parse_deal_spec(constraints)


def sample(fixed, constraints=None, voids=None, n=300, rng=None, max_tries=2_000_000, batch=20_000, keyed=False):
    """Deal the cards not in `fixed` so that every seat ends with 13 cards.

    fixed        {seat: list of cards that seat is known to hold (its whole hand, cards it played, a lead card)}
    constraints  deal spec (see constraints.py): per seat on the full 13 cards (fixed + dealt), and per pair
    voids        {seat: set of suits}: the dealt (unknown) cards of that seat contain none of these suits
    keyed        deals that carry over to the next card: every candidate gives each of the 52 cards its own random
                 number, whatever is known already, and the hidden hands take the cards in that order. When a hidden
                 hand then plays a card it held in a candidate, that candidate stays the same deal (about half of them
                 per card played), so its double dummy and features are still known (dds.py, fastplay.py). Every
                 position still gets a fair draw, and the same seed gives the same deals however you got there.
    Returns (list of {seat: 'S.H.D.C'}, number of candidate deals looked at)."""
    rng = rng or np.random.default_rng()
    acc = np.random.default_rng(int(rng.integers(2 ** 62))) if keyed else None      # weighing draws from its own stream
    fixed = {s: list(fixed.get(s, [])) for s in SEATS}
    used = [c for s in SEATS for c in fixed[s]]
    if len(set(used)) != len(used):
        raise DL.InputError('a card is given to two hands')
    for s in SEATS:
        if len(fixed[s]) > 13: raise DL.InputError(f'{s} has more than 13 cards')
    pool = [c for c in ALL if c not in set(used)]
    need = [13 - len(fixed[s]) for s in SEATS]
    if sum(need) != len(pool):
        raise DL.InputError('the known cards do not add up to a deal')
    if keyed and voids:                       # a suit only one hidden hand can still hold goes there, instead of waiting for it
        for su in SUITS:
            can = [s for k, s in enumerate(SEATS) if need[k] and su not in voids.get(s, ())]
            if len(can) == 1: fixed[can[0]] += [c for c in pool if c[0] == su]
        used = set(sum(fixed.values(), [])); pool = [c for c in pool if c not in used]
        need = [13 - len(fixed[s]) for s in SEATS]
        if min(need) < 0: return [], 0        # more cards than fit: no deal is consistent with the play
    try:
        specs, pairs = CON.parse_deal_spec(constraints)
    except Exception as e:
        raise DL.InputError(f'constraints not understood: {e}')
    from . import bidfreq as BF               # weights per hand from the auction (spec['freq']): dealt by rejection
    facs = {}
    for s in list(specs):
        if specs[s].get('freq'):
            specs[s], f = BF.loosen(specs[s])
            if f is not None and len(fixed[s]) < 13: facs[s] = f
    if facs: max_tries *= 6                   # weighing rejects more of the candidates
    cap = 0.0; warm = []                      # the ceiling of the weights, set on the first batches (2% of the mass above it is cut)
    voids = voids or {}
    pool_ix = np.array([CON.card_ix(c) for c in pool], np.int64)
    psuit = np.array([SUIT_OF[c] for c in pool])
    fixed_ix = {s: [CON.card_ix(c) for c in fixed[s]] for s in SEATS}
    offs = np.cumsum([0] + need)
    # seats that need evaluating: constrained, in a pair constraint, or with voids
    eval_seats = set(specs) | {p['seats'].upper()[i] for p in pairs for i in (0, 1)}
    got, tries = [], 0
    while len(got) < n and tries < max_tries:
        B = min(batch, max_tries - tries); tries += B
        if keyed: draw = rng.random((B, 52), dtype=np.float32)[:, pool_ix]; u = acc.random(B)
        elif len(pool): draw = rng.random((B, len(pool)))
        perm = np.argsort(draw, axis=1) if len(pool) else np.zeros((B, 0), int)
        ok = np.ones(B, bool); feats = {}
        for k, s in enumerate(SEATS):
            idx = perm[:, offs[k]:offs[k + 1]]
            for su in voids.get(s, ()):
                ok &= ~(psuit[idx] == SUITS.index(su)).any(1)
            if s in eval_seats:
                H = np.zeros((B, 52), bool)
                if idx.shape[1]: H[np.arange(B)[:, None], pool_ix[idx]] = True
                if fixed_ix[s]: H[:, fixed_ix[s]] = True
                feats[s] = CON.Feats(H)
                if s in specs: ok &= CON.clause(feats[s], specs[s])
        for p in pairs:
            ok &= CON.pair_mask(feats, p)
        if facs:
            w = np.ones(B)
            for s, f in facs.items(): w *= BF.weight(f, feats[s].hcp, feats[s].L.astype(np.int64))
            if not cap:
                warm.append((perm[ok], w[ok], u[ok] if keyed else None))
                if sum(len(x[1]) for x in warm) < 4000 and len(warm) < 5 and tries < max_tries: continue
                perm = np.concatenate([x[0] for x in warm]); w = np.concatenate([x[1] for x in warm]); ok = np.ones(len(w), bool)
                if keyed: u = np.concatenate([x[2] for x in warm])
                warm = []
                if not len(w): cap = 1.0; continue
                v = np.sort(w)[::-1]; cap = float(v[min(np.searchsorted(np.cumsum(v), 0.02 * v.sum()), len(v) - 1)])
            ok &= (u if keyed else rng.random(len(w))) * cap < w
        take = np.where(ok)[0][:n - len(got)]
        if len(got) + len(take) >= n and len(take):
            tries -= max(0, B - (int(take[-1]) + 1))
        for i in take:
            hands = {}
            for k, s in enumerate(SEATS):
                cards = set(fixed[s]) | {pool[j] for j in perm[i, offs[k]:offs[k + 1]]}
                hands[s] = '.'.join(''.join(r for r in RANKS if su + r in cards) for su in SUITS)
            got.append(hands)
        from . import progress
        progress.report('schudden', len(got), n)
        if len(pool) == 0: break
    return got, tries


# ------------------------------------------------------------------ state of the play
def trick_winner(trick, leader, strain):
    """trick: 4 cards in order from `leader`. Returns the winning seat."""
    led = trick[0][0]; best = 0
    def key(c):
        return (2 if strain != 'N' and c[0] == strain else 1 if c[0] == led else 0, -RANKS.index(c[1]))
    for k in range(1, 4):
        if key(trick[k]) > key(trick[best]): best = k
    return SEATS[(SEATS.index(leader) + best) % 4]


def replay(hands, declarer, strain, played):
    """Walk through the cards played. `hands` holds the seats whose cards are known ({seat: 'S.H.D.C'}); other seats
    may play any card that is not known elsewhere and not yet played. Returns the state: remaining cards of the known
    seats, cards played per seat, who is to play, the current trick, completed tricks, tricks won, the suits each
    seat has shown out of, and the cards the player to move may play (for an unknown player: every unseen card
    outside the suits it is void in). Raises on an impossible card."""
    known = {s: DL.hand_cards(h) for s, h in hands.items() if h}
    rem = {s: list(known[s]) for s in known}
    in_known = {c for v in known.values() for c in v}
    leader = DL.LHO[declarer]; trick = []; tricks = []; won = {'decl': 0, 'def': 0}
    seen = {s: [] for s in SEATS}; voids = {s: set() for s in SEATS}; side = {declarer, DL.PARTNER[declarer]}
    gone = set()
    for c in played:
        mover = SEATS[(SEATS.index(leader) + len(trick)) % 4]
        if c in gone:
            raise DL.InputError(f'{c} has already been played')
        if mover in rem:
            if c not in rem[mover]:
                raise DL.InputError(f'{c} is not in the hand of {mover}')
            if trick and c[0] != trick[0][0] and any(x[0] == trick[0][0] for x in rem[mover]):
                raise DL.InputError(f'{mover} must follow suit')
            rem[mover].remove(c)
        else:
            if c in in_known:
                raise DL.InputError(f'{c} is in a known hand, not in the hand of {mover}')
            if c[0] in voids[mover]:
                raise DL.InputError(f'{mover} has shown out of this suit')
            if len(seen[mover]) >= 13:
                raise DL.InputError(f'{mover} has no cards left')
        if trick and c[0] != trick[0][0]:
            voids[mover].add(trick[0][0])
        gone.add(c); trick.append(c); seen[mover].append(c)
        if len(trick) == 4:
            w = trick_winner(trick, leader, strain)
            tricks.append(dict(leader=leader, cards=trick, winner=w)); won['decl' if w in side else 'def'] += 1
            leader, trick = w, []
    mover = SEATS[(SEATS.index(leader) + len(trick)) % 4]
    if mover in rem:
        own = rem[mover]
        legal = own if not trick or not any(x[0] == trick[0][0] for x in own) else [x for x in own if x[0] == trick[0][0]]
    else:
        legal = [c for c in ALL if c not in in_known and c not in gone and c[0] not in voids[mover]]
    return dict(remain=rem, leader=leader, trick=trick, tricks=tricks, won=won, mover=mover, legal=legal, played_by=seen,
                voids=voids, done=len(tricks) == 13, side=side, known=sorted(known, key=SEATS.index))


def _decl_total(st, mover, v):
    """Tricks the declaring side ends with if the mover's side takes v of the remaining tricks."""
    left = 13 - len(st['tricks'])
    return st['won']['decl'] + (v if mover in st['side'] else left - v)


def viewer_of(st, declarer, played):
    """Who decides for the player to move, and which seats that player sees: own hand, and dummy once the opening
    lead is on the table. Dummy's cards are chosen by declarer."""
    dummy = DL.PARTNER[declarer]; mover = st['mover']
    viewer = declarer if mover in (declarer, dummy) else mover
    known = [viewer] + ([dummy] if played else [])
    return viewer, sorted(set(known), key=SEATS.index)


def position(hands, level, strain, declarer, played):
    """The state of the play for the player to move. With all four hands known, also the double dummy value of every
    legal card (the declaring side's final trick count). Says whether single dummy is possible: the player who
    decides must be one whose hand is known, and so must dummy once it is on the table."""
    st = replay(hands, declarer, strain, played)
    viewer, sees = viewer_of(st, declarer, played)
    out = dict(mover=st['mover'], legal=st['legal'], mover_known=st['mover'] in st['remain'], trick=st['trick'],
               trick_leader=st['leader'], tricks=[dict(t) for t in st['tricks']], won=st['won'], done=st['done'],
               need=level + 6, remain={s: st['remain'].get(s) for s in SEATS}, played_by=st['played_by'],
               voids={s: sorted(v) for s, v in st['voids'].items()}, known=st['known'], viewer=viewer, sees=sees,
               sd_possible=(not st['done']) and all(s in st['remain'] for s in sees), dd=None)
    if st['done'] or len(st['remain']) < 4:
        return out
    rem = {s: [c for c in st['remain'][s]] for s in SEATS}
    res = dds.solve([dict(remain=rem, strain=strain, first=st['leader'], trick=st['trick'])])[0]
    out['dd'] = {c: _decl_total(st, st['mover'], res[c]) for c in st['legal']}
    out['dd_now'] = max(out['dd'].values()) if st['mover'] in st['side'] else min(out['dd'].values())
    return out


def position_sd(hands, level, strain, declarer, played, constraints=None, n=200, seed=None, max_tries=2_000_000):
    """Single dummy value of every legal card for the player to move, from what the player who decides can see."""
    t0 = time.time()
    st = replay(hands, declarer, strain, played)
    if st['done']:
        raise DL.InputError('the play is over')
    viewer, sees = viewer_of(st, declarer, played)
    if not all(s in st['remain'] for s in sees):
        raise DL.InputError('single dummy needs the hand of the player who decides (and dummy)')
    full = {s: DL.hand_cards(hands[s]) for s in sees}
    fixed = {s: (full[s] if s in sees else list(st['played_by'][s])) for s in SEATS}
    specs, pairs = CON.parse_deal_spec(constraints)
    cons = {'seats': {s: v for s, v in specs.items() if s not in sees}, 'pairs': pairs}
    deals, tries = sample(fixed, cons, {s: st['voids'][s] for s in SEATS if s not in sees}, n,
                          np.random.default_rng(seed), max_tries)
    t1 = time.time()
    if not deals:
        return dict(viewer=viewer, known=sees, n_accepted=0, n_tried=int(tries), seconds=round(time.time() - t0, 2))
    played_set = set(played); pos = []
    for h in deals:
        rem = {s: [c for c in DL.hand_cards(h[s]) if c not in played_set] for s in SEATS}
        pos.append(dict(remain=rem, strain=strain, first=st['leader'], trick=st['trick']))
    res = dds.solve(pos); need = level + 6
    tot = np.array([[_decl_total(st, st['mover'], r[c]) for c in st['legal']] for r in res])
    per = {c: dict(p_make=float((tot[:, j] >= need).mean()), tricks=float(tot[:, j].mean()))
           for j, c in enumerate(st['legal'])}
    best = tot.max(1) if st['mover'] in st['side'] else tot.min(1)
    return dict(viewer=viewer, known=sees, mover=st['mover'], cards=per, n_accepted=len(deals), n_tried=int(tries),
                p_make_best=float((best >= need).mean()), seconds=round(time.time() - t0, 2),
                seconds_sampling=round(t1 - t0, 2), seconds_dd=round(time.time() - t1, 2))
