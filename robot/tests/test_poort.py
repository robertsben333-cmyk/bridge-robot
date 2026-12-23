"""De poort in de robot: altijd open geeft de keuze met Vkaart, altijd dicht die van double dummy alleen. python -m tests.test_poort MODEL"""
import sys, numpy as np, torch
torch.set_num_threads(1)
from bench import varianten; from bench.speel import bieding, lees
from robot.player import Board, SEATS, CARDS; from robot.poort import Poort; from robot.table import Table, deal
P = varianten.speler('nu,kap=24,kapv=1'); varianten.warm(P); G = bieding('bench/uit'); D = lees('bench/uit', 'nu,vk=0'); T = Table(None, P); echt = Poort(sys.argv[1]); tel = {}
class Vast:
    def __init__(s, v): s.v = v
    def winst(s, x): return s.v
i = 3001; B = Board(SEATS[i % 4], G[i]['vul'], G[i]['calls'], 'IMPs', 'ben'); h = deal(i); pl = [D[i]['RB'][1][j:j + 2] for j in range(0, 104, 2)]; K = {}
for naam, vk, poort, pt in (('zonder', 1, 0., None), ('open', 1, .01, Vast(1.)), ('dicht', 1, .01, Vast(0.)), ('dd', 0, 0., None), ('echt', 1, .003, echt)):
    P.vk, P.poort, P.pt = vk, poort, pt; T.sleutel = (i, 3); T.schoon(); T.log = []; K[naam] = [T.beslis(B, h, pl[:p]) for p in range(1, 44)]; tel[naam] = (sum(f.get('seconds', 0) for *_, f in T.log), sum(f.get('kap', 0) > 0 for *_, f in T.log))
v = lambda a, b: sum(x != y for x, y in zip(K[a], K[b])); print('verschillen open/zonder', v('open', 'zonder'), 'dicht/dd', v('dicht', 'dd'), 'echt/zonder', v('echt', 'zonder'), '| seconden, keer Vkaart', tel)
assert v('open', 'zonder') <= 1 and v('dicht', 'dd') == 0 and tel['dicht'][1] == 0; print('POORT OK')
