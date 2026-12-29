import collections, glob, os, re, subprocess, pandas as pd
import conv
W = os.environ['W']; d = W + '/vt'; FULL = os.environ.get('FULL') == '1'
subprocess.run(['kaggle', 'datasets', 'download', 'xavierfriesen/vugraph-tables', '-p', d, '--unzip'], capture_output=True, check=True)
F = sorted(p for p in glob.glob(d + '/**/*.tmp', recursive=True) if os.path.isfile(p)); o = conv.Out('vugraph', conv.final_deals(os.environ['PRIVE'])); n = 0; ev = collections.Counter(); bad = collections.Counter()
for p in F:
    h = open(p, 'rb').read(2); a = pd.read_csv(p, dtype=str, keep_default_na=False, compression='gzip' if h == b'\x1f\x8b' else None)
    for r in a.itertuples(index=False):
        n += 1; ev[r.event] += 1; c = f"{r.level}{r.strain}{'X' * int(r.dbl or 0)}"
        if r.auction and not conv.auction(r.auction, r.dealer) and len(bad) < 40: bad[r.dealer + ' ' + r.auction] += 1
        o.add(n, r.event, conv.year(r.event), {'I': 'IMPs', 'P': 'MP', 'B': 'BAM'}.get(r.scoring, ''), r.dealer, r.vul, r.deal_pbn, r.auction, c, r.declarer, r.tricks, r.lead, r.play)
o.save(os.environ['PRIVE'], FULL)
print('auctions left out:', *list(bad)[:40], sep='\n  ')
print('titles changed:', len([e for e in ev if conv.VERSUS.search(e)]), [e for e in ev if conv.VERSUS.search(e)][:25]); print('titles:', [e for e, _ in ev.most_common(4000)][::60])
