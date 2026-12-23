"""Opening-lead table through the DDS.dll that Bridge Compass installs (DDS 2.9.0, the same solver endplay bundles).

Used when endplay cannot be installed (no endplay wheel for this Python version). Adapted from bridgelab/dds.py:
SolveAllChunksBin with solutions=3 scores every legal lead; cards DDS reports as equal are expanded.
Set RDD_DDS (or BRIDGELAB_DDS) to the full path of DDS.dll if it is not in the default place.
"""
import ctypes, os, threading
from pathlib import Path

_PATHS = (r"C:\Program Files\Bridge Compass\DDS.dll", r"C:\Program Files (x86)\Bridge Compass\DDS.dll")
MAXNOOFBOARDS = 200
SEATS = 'NESW'; SUITS = 'SHDC'; RANKS = 'AKQJT98765432'; STRAINS = 'SHDCN'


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


def find_dll():
    for p in [os.environ.get('RDD_DDS'), os.environ.get('BRIDGELAB_DDS'), *_PATHS]:
        if p and Path(p).is_file():
            return p
    raise FileNotFoundError('Neither endplay nor DDS.dll found. Install endplay (Python 3.11-3.13) or Bridge Compass, '
                            'or set RDD_DDS to the path of DDS.dll.')


_dll = None; _lock = threading.Lock(); _boards = None; _solved = None


def _load():
    global _dll, _boards, _solved
    if _dll is None:
        _dll = ctypes.CDLL(find_dll()); _dll.SetMaxThreads(ctypes.c_int(0))
        _boards, _solved = _Boards(), _SolvedBoards()
    return _dll


def solve_leads(items):
    """items: (hands {seat: 'S.H.D.C'}, declarer, strain). Returns per item {card: tricks for declarer} over the leader's
    13 cards."""
    dll = _load(); out = []
    with _lock:
        for start in range(0, len(items), MAXNOOFBOARDS):
            chunk = items[start:start + MAXNOOFBOARDS]; _boards.noOfBoards = len(chunk)
            for i, (hands, dec, st) in enumerate(chunk):
                b = _boards.deals[i]; b.trump = STRAINS.index(st); b.first = (SEATS.index(dec) + 1) % 4
                for j in range(3): b.currentTrickSuit[j] = 0; b.currentTrickRank[j] = 0
                for si_seat, seat in enumerate(SEATS):
                    for si, part in enumerate(hands[seat].split('.')):
                        bits = 0
                        for r in part: bits |= 1 << (14 - RANKS.index(r))
                        b.remainCards[si_seat][si] = bits
                _boards.target[i] = -1; _boards.solutions[i] = 3; _boards.mode[i] = 0
            rc = dll.SolveAllChunksBin(ctypes.byref(_boards), ctypes.byref(_solved), ctypes.c_int(1))
            if rc != 1:
                raise RuntimeError(f'SolveAllChunksBin returned {rc}')
            for i, (hands, dec, st) in enumerate(chunk):
                sb = _solved.solvedBoard[i]; res = {}
                for k in range(sb.cards):
                    s = SUITS[sb.suit[k]]; tricks = 13 - sb.score[k]           # score is the leader's side
                    res[s + RANKS[14 - sb.rank[k]]] = tricks
                    eq = sb.equals[k]
                    while eq:
                        bit = eq & -eq; res[s + RANKS[14 - (bit.bit_length() - 1)]] = tricks; eq ^= bit
                leader = SEATS[(SEATS.index(dec) + 1) % 4]
                cards = [s + r for s, part in zip(SUITS, hands[leader].split('.')) for r in part]
                if set(cards) != set(res):
                    raise RuntimeError('DDS.dll lead table does not match the leader\'s cards')
                out.append(res)
    return out
