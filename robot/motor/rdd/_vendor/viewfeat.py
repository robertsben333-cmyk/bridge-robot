# Declarer's view: the same table with East/West hidden. All 26 hidden cards go to declarer's LHO, so every feature
# sees only what declarer sees; DD of the real layout is removed (dd = need, classes are tricks - need); the opening
# lead is an input for half of the rows. Probes: N/S of the 4H deal with a given lead, neither trained nor tested on.
import numpy as np
import pandas as pd

SUITS = 'SHDC'; RANKS = 'AKQJT98765432'; SEATS = ['S', 'W', 'N', 'E']
PARTNER = {'N': 'S', 'S': 'N', 'E': 'W', 'W': 'E'}; LHO = {'N': 'E', 'E': 'S', 'S': 'W', 'W': 'N'}
PROBE = 'S:JT2.AQ982.J95.K9 K76.T4.AQT82.J72 AQ8.J53.743.AQT4 9543.K76.K6.8653'
LEADS = ['', 'DA', 'DQ', 'D2', 'DK', 'C2', 'CJ', 'S6', 'SK', 'H4', 'HT']

def view_pbn(pbn, dec):
    H = dict(zip(SEATS, [h.split('.') for h in pbn[2:].split(' ')])); a, b = H[dec], H[PARTNER[dec]]
    hid = '.'.join(''.join(r for r in RANKS if r not in a[i] + b[i]) for i in range(4))
    V = {dec: '.'.join(a), PARTNER[dec]: '.'.join(b), LHO[dec]: hid, PARTNER[LHO[dec]]: '...'}
    return 'S:' + ' '.join(V[s] for s in SEATS)

def to_view(df):
    df = df.copy(); df['probe'] = 0
    r = df.iloc[[0] * len(LEADS)].copy(); r.index = np.arange(len(LEADS)) + int(df.index.max()) + 1
    for c, v in dict(deal_pbn=PROBE, level=4, strain='H', declarer='S', dbl=0, nt=0, denom='major', scoring_label='IMPs', decl_vul='not vul',
                     need=10, tricks=10, has_play=0, def_gift=0, test_deal=2, test_recent=0, probe=1, hold_S='JTx/AQ8', hold_H='AQ98x/Jxx',
                     hold_D='xxx/J9x', hold_C='AQTx/K9').items(): r[c] = v
    r['lead'] = [x or None for x in LEADS]
    df = pd.concat([df, r], axis=0)
    df['deal_pbn'] = [view_pbn(p, d) for p, d in zip(df['deal_pbn'].values, df['declarer'].values)]
    df['dd'] = df['need']; df['margin'] = 0; df['leads_beating'] = 0; df['lead_dd'] = None
    df['resid'] = df['tricks'] - df['need']
    print('declarer view:', len(df), 'rows, East/West hidden;', len(LEADS), 'probe rows', flush=True)
    return df

def lead_input(df, ylead):
    shown = (np.random.default_rng(1).random(len(df)) < 0.5) | (df['probe'].values == 1)
    L = np.zeros((len(df), 52), np.float32); ok = shown & (ylead >= 0); L[np.where(ok)[0], ylead[ok]] = 1
    return L.reshape(-1, 4, 13)

def report(df, net, run, P_test, te, tag):
    import torch, torch.nn.functional as Fn
    pj = np.where(df['probe'].values == 1)[0]; net.eval()
    with torch.no_grad(): P = Fn.softmax(run(pj)[0], -1).cpu().numpy()
    net.train(); print('VIEW PROBES', tag, ': 4H by South, declarer sees N/S; P(make) and expected tricks by opening lead')
    for k, i in enumerate(pj):
        ld = df['lead'].values[i]; ld = ld if isinstance(ld, str) else 'unknown'
        print(f"  lead {ld:8s} P(make) {P[k][3:].sum():.3f}   tricks {10 + (P[k] * np.arange(-3, 4)).sum():.2f}")
    d = df.iloc[te]; made = (d['tricks'].values >= d['need'].values); pm = P_test[:, 3:].sum(1); b = np.minimum((pm * 10).astype(int), 9)
    print('calibration on both test sets (predicted P(make) against made):')
    for q in range(10):
        if (b == q).any(): print(f'  {q / 10:.1f}-{(q + 1) / 10:.1f}  n {int((b == q).sum()):6d}  predicted {pm[b == q].mean():.3f}  made {made[b == q].mean():.3f}')
    print('Brier on making', round(float(np.mean((pm - made) ** 2)), 4), '| base rate', round(float(made.mean()), 3), flush=True)
