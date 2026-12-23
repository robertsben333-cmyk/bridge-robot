"""Stand-in for the parts of endplay that rdd_play.py uses (Deal, Denom, Player, solve_board), for a Python without
an endplay wheel (Python 3.14 on Windows). Double dummy goes through rdd/dds.py: the same DDS 2.9 solver, SolveBoard
with solutions 3 and the cards DDS reports as equal expanded, exactly what endplay 0.5's solve_board returns.
Only put on the import path when the real endplay cannot be imported (see rdd/options.py)."""
