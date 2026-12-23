"""Waar gaat de tijd van de robot heen? python -m bench.tijd VARIANT SPEL.. ; per beslissing seconden, makkelijk of moeilijk, en een profiel"""
import cProfile, json, os, pstats, sys, time
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['RDD_MSOLVER_THREADS'] = '1'
import numpy as np, torch; torch.set_num_threads(1)
from bench import varianten, namaak; from bench.speel import bieding; from bench.snelspel import zaad
from robot.player import Board, SEATS, CARDS; from robot.table import deal
P = varianten.speler(sys.argv[1]); varianten.warm(P); G = bieding('bench/uit/snel'); X = []; pr = cProfile.Profile()
for i in map(int, sys.argv[2:]):
    B = Board(SEATS[i % 4], G[i]['vul'], G[i]['calls'], 'IMPs', 'ben'); H = {SEATS[x]: [CARDS[c] for c in h] for x, h in enumerate(deal(i))}; pl = namaak.partij(P, B, H, np.random.default_rng(i)); du = P.R.PARTNER[B.dec]; se = P.R.history_seats(pl, P.R.LHO[B.dec], B.trump)[0]
    for kant in (0, 1):
        P.pool = {}
        for p in range(52):
            dek = se[p] in (B.dec, du)
            if dek != (kant == 0): continue
            P.gen.manual_seed(zaad(i, kant, p)); v = B.dec if dek else se[p]; t = time.time(); pr.enable(); c, f = P.card(B, {v: H[v], du: H[du]}, pl[:p]) if p else P.lead(B, H[se[0]]); pr.disable(); X.append((i, kant, p, time.time() - t, len(f.get('options', [])), f.get('los', -1), f.get('n', 0), CARDS.index(c)))
json.dump([(int(x[0]), x[1], x[2], x[7]) for x in X], open(f'bench/uit/keus_{sys.argv[1]}.json', 'w')); X = np.array([x[1:] for x in X], float); print('seconden per tafel', round(X[:, 2].sum() / 2 / len(sys.argv[2:]), 1))
for n, k in (('uitkomst', X[:, 1] == 0), ('een kaart', (X[:, 3] <= 1) & (X[:, 1] > 0)), ('makkelijk', (X[:, 3] > 1) & (X[:, 4] <= 1e-3) & (X[:, 1] > 0)), ('moeilijk', (X[:, 3] > 1) & (X[:, 4] > 1e-3))): print(f'  {n:10s} {k.sum()} beslissingen, {X[k, 2].sum():.1f} s, {X[k, 2].mean() if k.any() else 0:.2f} s elk')
pstats.Stats(pr).sort_stats('cumtime').print_stats(r'robot/robot|msolver.py.*position|dds.py.*solve|fastplay|api.py|vk4|consfeat|v9feat|engine.py')
