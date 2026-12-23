"""endplay.dds stand-in: solve_board through rdd/dds.py (DDS 2.9 via ctypes)."""
from .types import Card


def solve_board(deal):
    """(card, tricks for the side to play from here on) for every legal card, equal cards expanded."""
    from rdd import dds
    res = dds.solve([deal.position()])[0]
    return [(Card(c), v) for c, v in res.items()]
