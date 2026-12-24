import cProfile, pstats, os, sys, time
os.environ['RDD_MSOLVER_THREADS'] = '1'; os.environ['OMP_NUM_THREADS'] = '1'
sys.path.insert(0, os.getcwd()); import torch; torch.set_num_threads(1)
from robot.table import *; from bench.speel import lees
ben_env.thread_env(False); M = os.path.abspath('bench/uit'); b = lees(M, 'basis'); ben = load_ben('ref', M + '/ben_conf'); T = Table(ben, None)
if len(sys.argv) > 1: from bench import snelben; snelben.zet(ben)
for i in [int(x) for x in os.environ.get('SP', '2000').split(',')]:
    g = b[i]; pr = cProfile.Profile(); pr.enable(); t = time.time(); r = T.play(deal(i), i % 4, g['vul'], g['calls']); pr.disable(); print(i, r[0], round(time.time() - t, 1), 'zelfde kaarten:', ''.join(CARDS[x] for _, x in r[1]) == g['BB'][1], g['BB'][2])
pstats.Stats(pr).sort_stats('tottime').print_stats(22)
