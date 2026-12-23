"""Double dummy: the solver of Xue Hong (rdd/msolver.py, about three times as fast per core) when it is there, else
DDS 2.9 with ctypes (the solver the training data used; endplay bundles it). Both give the same answers; RDD_SOLVER=dds
forces DDS. backend() says which one rekent.

Library: RDD_DDS or BRIDGELAB_DDS if set; the copy in rdd/data/dds (it ships with the app); on Windows the DDS.dll of
Bridge Compass; else the libdds that endplay ships. Struct layout and the 'equals' expansion follow bridgelab/dds.py.

solve(positions) scores every legal card at any point of the play: a position is the cards each seat still holds
(not counting the cards already on the table in the current trick), trump, the seat that led the current trick and
the cards of the current trick so far. The result per card is the number of tricks still to come (current trick
included) for the side that is to play.
"""
import collections, ctypes, importlib.util, os, sys, threading
from pathlib import Path

MAXNOOFBOARDS = 200
SEATS = 'NESW'; SUITS = 'SHDC'; RANKS = 'AKQJT98765432'; STRAINS = 'SHDCN'
_WIN = (r"C:\Program Files\Bridge Compass\DDS.dll", r"C:\Program Files (x86)\Bridge Compass\DDS.dll")


class _Deal(ctypes.Structure):
    _fields_ = [("trump", ctypes.c_int), ("first", ctypes.c_int), ("currentTrickSuit", ctypes.c_int * 3),
                ("currentTrickRank", ctypes.c_int * 3), ("remainCards", (ctypes.c_uint * 4) * 4)]


class _Boards(ctypes.Structure):
    _fields_ = [("noOfBoards", ctypes.c_int), ("deals", _Deal * MAXNOOFBOARDS), ("target", ctypes.c_int * MAXNOOFBOARDS),
                ("solutions", ctypes.c_int * MAXNOOFBOARDS), ("mode", ctypes.c_int * MAXNOOFBOARDS)]


class _FutureTricks(ctypes.Structure):
    _fields_ = [("nodes", ctypes.c_int), ("cards", ctypes.c_int), ("suit", ctypes.c_int * 13), ("rank", ctypes.c_int * 13),
                ("equals", ctypes.c_int * 13), ("score", ctypes.c_int * 13)]


class _SolvedBoards(ctypes.Structure):
    _fields_ = [("noOfBoards", ctypes.c_int), ("solvedBoard", _FutureTricks * MAXNOOFBOARDS)]


MAXNOOFTABLES = 40


class _TableDeal(ctypes.Structure):
    _fields_ = [("cards", (ctypes.c_uint * 4) * 4)]


class _TableDeals(ctypes.Structure):
    _fields_ = [("noOfTables", ctypes.c_int), ("deals", _TableDeal * (MAXNOOFTABLES * 5))]


class _TableResults(ctypes.Structure):
    _fields_ = [("resTable", (ctypes.c_int * 4) * 5)]


class _TablesRes(ctypes.Structure):
    _fields_ = [("noOfBoards", ctypes.c_int), ("results", _TableResults * (MAXNOOFTABLES * 5))]


class _ParResults(ctypes.Structure):
    _fields_ = [("parScore", (ctypes.c_char * 16) * 2), ("parContractsString", (ctypes.c_char * 128) * 2)]


class _AllParResults(ctypes.Structure):
    _fields_ = [("presults", _ParResults * MAXNOOFTABLES)]


def find_lib():
    cands = [os.environ.get('RDD_DDS'), os.environ.get('BRIDGELAB_DDS'),
             str(Path(__file__).resolve().parent / 'data' / 'dds' / ('dds.dll' if sys.platform == 'win32' else 'libdds.so'))]
    if sys.platform == 'win32':
        cands += list(_WIN)
    spec = importlib.util.find_spec('endplay')
    if spec and spec.submodule_search_locations:
        d = Path(list(spec.submodule_search_locations)[0]) / '_dds'
        cands += [str(p) for p in d.glob('*dds*.so*')] + [str(p) for p in d.glob('*dds*.dll')]
    for p in cands:
        if p and Path(p).is_file():
            return p
    raise FileNotFoundError('DDS not found: rdd/data/dds is missing. Put it back, install Bridge Compass (DDS.dll) or endplay, or set RDD_DDS to the '
                            'path of DDS.dll / libdds.so.')


_lib = None; _lock = threading.Lock(); _boards = None; _solved = None


def _load():
    global _lib, _boards, _solved
    if _lib is None:
        _lib = ctypes.CDLL(find_lib()); _lib.SetMaxThreads(ctypes.c_int(0))
        _boards, _solved = _Boards(), _SolvedBoards()
    return _lib


def library():
    return find_lib()


def backend():
    """'macroxue' (rdd/msolver.py) or 'dds'."""
    if os.environ.get('RDD_SOLVER', '').lower() == 'dds':
        return 'dds'
    from . import msolver
    return 'macroxue' if msolver.pool() is not None else 'dds'


MS_MIN = int(os.environ.get('RDD_MSOLVER_MIN', 0))       # 0: alles door msolver
_DDS_THERE = None


def _dds_there():
    global _DDS_THERE
    if _DDS_THERE is None:
        try:
            find_lib(); _DDS_THERE = True
        except Exception:
            _DDS_THERE = False
    return _DDS_THERE


def _cards_left(p):
    return len(p['remain']['N']) + (1 if 'N' in [SEATS[(SEATS.index(p['first']) + k) % 4] for k in range(len(p.get('trick') or []))] else 0)


def _deal_key(p):
    """Positions in the same trick of the same deal share the msolver caches: keep them together."""
    tr = p.get('trick') or []; f = SEATS.index(p['first'])
    hands = {s: list(p['remain'][s]) for s in SEATS}
    for k, c in enumerate(tr):
        hands[SEATS[(f + k) % 4]].append(c)
    return (p['strain'],) + tuple(tuple(sorted(hands[s])) for s in SEATS)


_CACHE = collections.OrderedDict(); CACHE_MAX = 40000      # solved positions, most recent last


def _key(p, solutions):
    return (p['strain'], p['first'], tuple(p.get('trick') or ()), solutions) + tuple(tuple(sorted(p['remain'][s])) for s in SEATS)


def solve(positions, solutions=3, label='double dummy'):
    """positions: list of dicts with remain {seat: list of cards like 'SA'}, strain ('S'..'N'), first (seat that led
    the current trick) and trick (cards played to it so far, in order). Returns per position {card: tricks for the
    side to play, from now to the end}. A batch goes to DDS in chunks of 200, solved on all cores.
    solutions 3: every legal card (equal cards expanded); 1: only a best card, faster when only the best value counts.
    Positions solved before (the last 40,000) come from a cache: DDS gives the same answer every time, and a rerun
    with the same seed, or a larger run (until.py), meets the same deals again. Reports progress (progress.py)."""
    from . import progress
    out = [None] * len(positions)
    with _lock:
        keys = [_key(p, solutions) for p in positions]; todo = []
        for i, k in enumerate(keys):
            r = _CACHE.get(k)
            if r is None: todo.append(i)
            else: _CACHE.move_to_end(k); out[i] = dict(r)
        if todo: progress.report(label, 0, len(todo))
        if todo and backend() == 'macroxue':
            from . import msolver
            # kleine eindspelen (minder dan MS_MIN kaarten per hand) rekent DDS sneller: in één batch op alle kernen
            small = [pi for pi in todo if _cards_left(positions[pi]) < MS_MIN] if _dds_there() else []
            ss = set(small)
            order = sorted((pi for pi in todo if pi not in ss), key=lambda pi: _deal_key(positions[pi]))
            try:
                res = msolver.solve([positions[pi] for pi in order], solutions,
                                    report=lambda d: progress.report(label, d, len(todo)))
            except (progress.Cancelled, KeyboardInterrupt):
                raise
            except Exception as e:                       # terug naar DDS voor deze batch
                import logging; logging.getLogger('rdd').warning('msolver: %s; DDS rekent deze batch', e)
                res = None
            if res is not None:
                for pi, r in zip(order, res):
                    out[pi] = r; _CACHE[keys[pi]] = dict(r)
                while len(_CACHE) > CACHE_MAX:
                    _CACHE.popitem(last=False)
                todo = small
        # DDS geeft in een batch soms een verkeerde uitkomst als twee posities dezelfde resterende kaarten hebben maar
        # een andere lopende slag (de scheduler deelt dan zijn transpositietabel). Zulke posities gaan daarom in aparte
        # batches; gelijke posities worden een keer opgelost.
        first, dup, rounds = {}, [], []
        for pi in todo:
            if keys[pi] in first: dup.append(pi); continue
            first[keys[pi]] = pi; rk = keys[pi][4:]
            for seen, lst in rounds:
                if rk not in seen: seen.add(rk); lst.append(pi); break
            else: rounds.append(({rk}, [pi]))
        chunks = [lst[a:a + MAXNOOFBOARDS] for _, lst in rounds for a in range(0, len(lst), MAXNOOFBOARDS)]
        lib = _load() if chunks else None
        done = 0
        for idx in chunks:
            _boards.noOfBoards = len(idx)
            for i, pi in enumerate(idx):
                p = positions[pi]
                b = _boards.deals[i]; b.trump = STRAINS.index(p['strain']); b.first = SEATS.index(p['first'])
                tr = p.get('trick') or []
                for j in range(3):
                    if j < len(tr):
                        b.currentTrickSuit[j] = SUITS.index(tr[j][0]); b.currentTrickRank[j] = 14 - RANKS.index(tr[j][1])
                    else:
                        b.currentTrickSuit[j] = 0; b.currentTrickRank[j] = 0
                for si_seat, seat in enumerate(SEATS):
                    bits = [0, 0, 0, 0]
                    for c in p['remain'][seat]:
                        bits[SUITS.index(c[0])] |= 1 << (14 - RANKS.index(c[1]))
                    for k in range(4):
                        b.remainCards[si_seat][k] = bits[k]
                _boards.target[i] = -1; _boards.solutions[i] = solutions; _boards.mode[i] = 1
            rc = lib.SolveAllChunksBin(ctypes.byref(_boards), ctypes.byref(_solved), ctypes.c_int(1))
            if rc != 1:
                raise RuntimeError(f'DDS SolveAllChunksBin returned {rc}')
            for i, pi in enumerate(idx):
                sb = _solved.solvedBoard[i]; res = {}
                for k in range(sb.cards):
                    s = SUITS[sb.suit[k]]; v = sb.score[k]
                    res[s + RANKS[14 - sb.rank[k]]] = v
                    eq = sb.equals[k]
                    while eq:
                        bit = eq & -eq; res[s + RANKS[14 - (bit.bit_length() - 1)]] = v; eq ^= bit
                out[pi] = res; _CACHE[keys[pi]] = dict(res)
            while len(_CACHE) > CACHE_MAX:
                _CACHE.popitem(last=False)
            done += len(idx); progress.report(label, done, len(todo))
        for pi in dup:
            out[pi] = dict(out[first[keys[pi]]])
    return out


def lead_tables(items):
    """items: (hands {seat: 'S.H.D.C'}, declarer, strain). Per item (dd, {card: declarer's DD tricks after that lead})
    over the opening leader's 13 cards; dd is declarer's tricks against the best lead."""
    pos = []
    for hands, dec, st in items:
        rem = {s: [su + r for su, part in zip(SUITS, hands[s].split('.')) for r in part] for s in SEATS}
        pos.append(dict(remain=rem, strain=st, first=SEATS[(SEATS.index(dec) + 1) % 4], trick=[]))
    out = []
    for (hands, dec, st), res in zip(items, solve(pos)):
        leader = SEATS[(SEATS.index(dec) + 1) % 4]
        cards = [su + r for su, part in zip(SUITS, hands[leader].split('.')) for r in part]
        if set(cards) != set(res):
            raise RuntimeError('DDS lead table does not match the leader\'s cards')
        ld = {c: 13 - v for c, v in res.items()}
        out.append((min(ld.values()), ld))
    return out


def dd_tables(deals):
    """deals: list of hands {seat: 'S.H.D.C'}. Per deal {strain: {declarer: tricks}} for all 5 strains and 4
    declarers (DDS CalcAllTables, no par)."""
    if deals and backend() == 'macroxue':
        from . import msolver, progress
        try:
            return msolver.tables(deals, report=lambda d: progress.report('double dummy: tabellen', d, len(deals)))
        except (progress.Cancelled, KeyboardInterrupt):
            raise
        except Exception as e:
            import logging; logging.getLogger('rdd').warning('msolver: %s; DDS rekent de tabellen', e)
    lib = _load(); out = []
    tf = (ctypes.c_int * 5)(0, 0, 0, 0, 0)
    with _lock:
        for start in range(0, len(deals), MAXNOOFTABLES):
            chunk = deals[start:start + MAXNOOFTABLES]
            td, res, par = _TableDeals(), _TablesRes(), _AllParResults(); td.noOfTables = len(chunk)
            for i, hands in enumerate(chunk):
                for h, seat in enumerate(SEATS):
                    for k, part in enumerate(hands[seat].split('.')):
                        bits = 0
                        for r in part:
                            bits |= 1 << (14 - RANKS.index(r))
                        td.deals[i].cards[h][k] = bits
            rc = lib.CalcAllTables(ctypes.byref(td), ctypes.c_int(-1), tf, ctypes.byref(res), ctypes.byref(par))
            if rc != 1:
                raise RuntimeError(f'DDS CalcAllTables returned {rc}')
            for i in range(len(chunk)):
                t = res.results[i].resTable
                out.append({st: {seat: int(t[si][h]) for h, seat in enumerate(SEATS)} for si, st in enumerate(STRAINS)})
    return out
