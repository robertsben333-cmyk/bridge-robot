import collections, glob, shutil, os, re, subprocess, pandas as pd
import conv
W = os.environ['W']; d = W + '/vt'; T = W + '/out'
subprocess.run(['kaggle', 'datasets', 'download', 'xavierfriesen/vugraph-tables', '-p', d, '--unzip'], capture_output=True, check=True)
subprocess.run(['kaggle', 'kernels', 'output', 'xavierfriesen/rdd-vugraph-spelers', '-p', W + '/sp'], capture_output=True)
P = {(r[0], r[1], r[2]): r[3:7] for r in pd.read_csv(W + '/sp/vugraph_players.csv.gz', dtype=str, keep_default_na=False)[['seg', 'board', 'room', 'player_N', 'player_E', 'player_S', 'player_W']].itertuples(index=False, name=None)}; print('players', len(P))
F = sorted(p for p in glob.glob(d + '/**/*.tmp', recursive=True) if os.path.isfile(p)); o = conv.Out('vugraph', conv.final_deals(os.environ['PRIVE']), T); n = 0; lo, hi = 10**9, 0; ev = collections.Counter(); bad = collections.Counter()
for p in F:
    h = open(p, 'rb').read(2); a = pd.read_csv(p, dtype=str, keep_default_na=False, compression='gzip' if h == b'\x1f\x8b' else None)
    for r in a.itertuples(index=False):
        n += 1; g = int(r.seg); lo, hi = min(lo, g), max(hi, g); ev[r.event] += 1; c = f"{r.level}{r.strain}{'X' * int(r.dbl or 0)}"
        if r.auction and not conv.auction(r.auction, r.dealer) and len(bad) < 40: bad[r.dealer + ' ' + r.auction] += 1
        o.add(n, r.event, conv.year(r.event), {'I': 'IMPs', 'P': 'MP', 'B': 'BAM'}.get(r.scoring, ''), r.dealer, r.vul, r.deal_pbn, r.auction, c, r.declarer, r.tricks, r.lead, r.play, who=P.get((r.seg, r.board, r.room), ('',) * 4))
o.save(); print('segments', lo, hi)
if o.n['usable'] > .8 * o.n['tables'] > 1.2e6:
    for f in glob.glob(T + '/*'): shutil.copy(f, os.environ['PRIVE'] + '/tafels/')
print('auctions left out:', *list(bad)[:40], sep='\n  ')
print('titles changed:', len([e for e in ev if conv.VERSUS.search(e)]), [e for e in ev if conv.VERSUS.search(e)][:25]); print('titles:', [e for e, _ in ev.most_common(4000)][::60])
