"""Wedstrijd tegen Ben, in de Ben-omgeving en vanuit deze map:

  python match.py 400 500 uit.jsonl [ref|full|naive]   spellen 400 tot 500 (Ben biedt met zijn netwerk en speelt op deze stand)
  python match.py tel uit.jsonl                         de uitslag, met standaardfout

Per spel drie keer hetzelfde contract: Ben tegen Ben, robot als leider tegen Ben, Ben als leider tegen de robot. Hervat waar
hij bleef. Meer processen tegelijk: geef elk een eigen reeks spellen en een eigen bestand; 'tel' leest er meer."""
import json, os, sys, traceback
import numpy as np


def tel(files):
    G = [json.loads(l) for f in files for l in open(f)]; F = [r for r in G if 'fout' in r]; G = [r for r in G if 'fout' not in r]; print(len(G), 'spellen,', len(F), 'fouten')
    for k, t in (('team', 'teamwedstrijd'), ('leider', 'alleen leiderspel'), ('tegen', 'alleen tegenspel')):
        x = np.array([r[k] for r in G]); print(f'{t:18s} {x.sum():+5d} IMP   {x.mean():+.2f} per spel (standaardfout {x.std(ddof=1) / len(x) ** .5:.2f})')


def main(a, b, out, preset='ref'):
    os.environ.setdefault('OMP_NUM_THREADS', '1'); out = os.path.abspath(out); work = os.path.join(os.path.dirname(out), 'ben_conf'); os.makedirs(work, exist_ok=True)
    from robot.table import Table, Player, load_ben, deal, VULS, VB, CARDS, imps, ben_env
    import torch; torch.set_num_threads(1)
    ben_env.thread_env(False); done = {json.loads(l)['i'] for l in open(out)} if os.path.exists(out) else set(); from robot.player import TEGEN_BEN; P = Player(**TEGEN_BEN); bidder = load_ben('naive', work); player = load_ben(preset, work); TB, T = Table(bidder, P), Table(player, P)
    for i in range(int(a), int(b)):
        if i in done: continue
        h, dl, vul = deal(i), i % 4, VULS[VB[i % 16]]
        try:
            calls = TB.bid(h, dl, vul); r = dict(i=i, calls=calls, vul=vul)
            if all(c == 'PASS' for c in calls): continue
            for k, d, f in (('BB', 'ben', 'ben'), ('RB', 'robot', 'ben'), ('BR', 'ben', 'robot')): t, c, s = T.play(h, dl, vul, calls, d, f); r[k] = [t, ''.join(CARDS[x] for _, x in c), s]
            B, (x, y, z) = T.B, (r[k][0] for k in ('BB', 'RB', 'BR')); p = B.pts
            r.update(contract=f"{B.level}{B.strain}{'X' * B.dbl}{B.dec}", team=int(imps(p[y] - p[z])), leider=int(imps(p[y] - p[x])), tegen=int(imps(p[x] - p[z])))
        except Exception as e: r = dict(i=i, fout=repr(e)[:300], tb=traceback.format_exc()[-1500:])
        with open(out, 'a') as o: o.write(json.dumps(r) + '\n')
        print({k: r.get(k) for k in ('i', 'contract', 'team', 'leider', 'tegen', 'fout')}, flush=True); ben_env.trim_heap()


if __name__ == '__main__': tel(sys.argv[2:]) if sys.argv[1] == 'tel' else main(*sys.argv[1:])
