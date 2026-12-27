"""Vier eigen robots spelen bewaarde contracten: hoeveel slagen maakt ons kaartspel tegen zichzelf? Naast dezelfde contracten tegen BEN (n4.jsonl).

  python -m bench.onder_ons maak A B MAP K DEEL     MAP met bod.jsonl; uitvoer MAP/uit/w*.pkl, per spel [slagen van de leider, kaarten]

Iedereen leest iedereen als eigen robot (zoals aan de speeltafel); de bieding blijft die van BEN."""
import contextlib, io, os, pickle, sys, time, traceback
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ['RDD_MSOLVER_THREADS'] = '1'
HIER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def maak(a, b, map_, K, deel):
    import torch; torch.set_num_threads(1)
    from bench import varianten as V
    from bench.tellen_imp import lees, per_paar
    from robot.player import Player, SNEL, Board, SEATS
    from robot.table import Table, deal
    with contextlib.redirect_stdout(io.StringIO()): P = Player(**{**SNEL, 'nlead': 200, 'tol': .3, 'tol_sl': .15, 'afg': .08, 'bm': 1, 'kbm': .75, 'snelt': 1}, sig=dict(wij='xavier', zij='xavier')); V.warm(P)
    bod = lees(f'{map_}/bod.jsonl'); T = Table(None, P); os.makedirs(f'{map_}/uit', exist_ok=True)
    for i in per_paar([i for i in range(a, b) if i % K == deel and any(c not in ('PASS', 'X', 'XX') for c in bod.get(i, {}).get('calls', []))]):
        g = bod[i]
        t = time.time(); h = deal(i); r = dict(i=i, fout=[])
        try:
            T.sleutel = (i, 11); T.log = []; T.schoon(); B = Board(SEATS[i % 4], g['vul'], g['calls'], 'IMPs', 'ben'); pl = []
            with contextlib.redirect_stdout(io.StringIO()):
                while len(pl) < 52: pl.append(T.beslis(B, h, pl))
            w = P.R.history_seats(pl, P.R.LHO[B.dec], B.trump)[1]; r['r'] = [sum(x in (B.dec, P.R.PARTNER[B.dec]) for x in w), ''.join(pl)]
        except Exception as e: r['fout'] = [repr(e)[:200], traceback.format_exc()[-500:]]
        r['s'] = time.time() - t
        with open(f'{map_}/uit/w{deel}.pkl', 'ab') as f: pickle.dump(r, f)
if __name__ == '__main__': sys.path.insert(0, HIER); x = sys.argv[1:]; maak(int(x[1]), int(x[2]), x[3], int(x[4]), int(x[5]))
