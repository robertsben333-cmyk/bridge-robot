"""Card-only double dummy features for the realistic DD model (screen of the Fable research proposals 3, 4 and 6).

  python ddalt.py --out OUT --pct 15

Reads OUT/clean.pkl. Takes the deals whose md5 bucket (0..99) is below --pct, so the subset is fixed and keeps the
same test_deal split. Per deal it solves the full DD table, and per declaring side present the table with the two
defenders' hands exchanged. Writes OUT/ddalt.pkl, indexed like clean.pkl, one row per table result, all in tricks
for the declaring side relative to DD for the actual contract:
  rightside      same strain declared by dummy
  tempo_dummy    same strain, dummy on lead to trick 1 (LHO declares in the table)
  tempo_decl     same strain, declarer on lead to trick 1 (RHO declares in the table)
  alt_S..alt_N   best of declarer and dummy in each strain (only with --alt 1: needs the full table)
  swap           this contract with the defenders' hands exchanged (whole-hand guess sensitivity)
  swap_right     same, declared by dummy, relative to rightside DD
  swap_abs       |swap|
With --walk 1 (default) it also plays the DD line per contract and adds, over tricks 2..12:
  def_leads, def_lead_onesuit, def_lead_cost, def_lead_goodmin   defenders on lead: how often, how often only one
                 suit keeps DD, summed mean loss of a random lead, lowest share of DD-keeping leads
  def_follow_crit/cost, decl_lead_crit/cost, decl_follow_crit/cost   choices where a card can lose a trick, and summed
                 mean loss, for defenders following and for declarer's side leading and following
  first_def_lead trick at which the defenders first win the lead after trick 1 (13 = never)
"""
import argparse, hashlib, os, time
import numpy as np
import pandas as pd
from endplay.types import Deal, Denom, Player
from endplay.dds import calc_all_tables

P = {'N': Player.north, 'E': Player.east, 'S': Player.south, 'W': Player.west}
D = {'S': Denom.spades, 'H': Denom.hearts, 'D': Denom.diamonds, 'C': Denom.clubs, 'N': Denom.nt}
PARTNER = {'N': 'S', 'S': 'N', 'E': 'W', 'W': 'E'}
LHO = {'N': 'E', 'E': 'S', 'S': 'W', 'W': 'N'}
RHO = {'N': 'W', 'W': 'S', 'S': 'E', 'E': 'N'}
COLS = ['rightside', 'tempo_dummy', 'tempo_decl', 'alt_S', 'alt_H', 'alt_D', 'alt_C', 'alt_N', 'swap', 'swap_right', 'swap_abs']

def swapped(d, side):
    e = d.copy()
    if side == 'NS':                       # NS declares: exchange East and West
        w = e.west.copy(); e.west = e.east.copy(); e.east = w
    else:
        n = e.north.copy(); e.north = e.south.copy(); e.south = n
    return e

def tables(deals, keep=None, chunk=32):     # DDS solves at most 40 full tables per call; keep = one strain only
    ex = [] if keep is None else [x for s, x in D.items() if s != keep]
    out = []
    for i in range(0, len(deals), chunk): out += calc_all_tables(deals[i:i + chunk], exclude=ex)
    return out

PL = {v: k for k, v in P.items()}
WCOLS = ['def_leads', 'def_lead_onesuit', 'def_lead_cost', 'def_lead_goodmin', 'def_follow_crit', 'def_follow_cost',
         'decl_lead_crit', 'decl_lead_cost', 'decl_follow_crit', 'decl_follow_cost', 'first_def_lead']

def walk(job):
    """Play the DD line (lowest of the DD-best cards at each turn) from the opening lead and record, at every choice
    after trick 1, how many cards keep DD and how many tricks a card picked at random would lose on average.
    Defenders on lead after winning a trick is the switch decision that DD always gets right."""
    pbn, dec, st = job
    from endplay.dds import solve_board
    d = Deal(pbn); d.trump = D[st]; d.first = P[LHO[dec]]
    side = {P[dec], P[PARTNER[dec]]}; dtr = done = 0; f = dict.fromkeys(WCOLS, 0.0); f['def_lead_goodmin'] = 1.0
    f['first_def_lead'] = 13.0
    while done < 12:
        p = d.curplayer; legal = list(d.legal_moves()); lead = len(d.curtrick) == 0
        if len(legal) > 1:
            rem = 13 - done; sol = list(solve_board(d)); ours = p in side
            v = np.array([dtr + (t if ours else rem - t) for _, t in sol])
            best = v.max() if ours else v.min(); cost = float(np.abs(v - best).mean())
            good = [c for (c, _), x in zip(sol, v) if x == best]
            if done >= 1:
                crit = len(good) < len(sol)
                if not ours and lead:
                    f['def_leads'] += 1; f['def_lead_cost'] += cost; f['def_lead_goodmin'] = min(f['def_lead_goodmin'], len(good) / len(sol))
                    f['first_def_lead'] = min(f['first_def_lead'], done)
                    f['def_lead_onesuit'] += int(len({c.suit for c, _ in sol}) > 1 and len({c.suit for c in good}) == 1)
                elif not ours: f['def_follow_crit'] += crit; f['def_follow_cost'] += cost
                elif lead: f['decl_lead_crit'] += crit; f['decl_lead_cost'] += cost
                else: f['decl_follow_crit'] += crit; f['decl_follow_cost'] += cost
            card = min(good, key=lambda c: c.rank.value)
        else: card = legal[0]
        d.play(card)
        if len(d.curtrick) == 0: done += 1; dtr += d.first in side
    return [f[c] for c in WCOLS]

def main(a):
    t0 = time.time()
    df = pd.read_pickle(os.path.join(a.out, 'clean.pkl'))
    b = np.array([int(hashlib.md5(p.encode()).hexdigest()[8:12], 16) % 100 for p in df['deal_pbn']])
    df = df[b < a.pct]
    df['side'] = np.where(df['declarer'].isin(['N', 'S']), 'NS', 'EW')
    pbns = df['deal_pbn'].unique(); deals = [Deal(p) for p in pbns]
    trip = df[['deal_pbn', 'side', 'strain']].drop_duplicates()
    print(f'rows {len(df)}  deals {len(pbns)}  swapped one-strain tables {len(trip)}', flush=True)
    ix = {p: i for i, p in enumerate(pbns)}; TS = {}; T = {}
    if a.alt: T = dict(zip(pbns, tables(deals)))
    else:                                   # only the contract's strain: about six times faster, no alt_ columns
        for st, g in df[['deal_pbn', 'strain']].drop_duplicates().groupby('strain'):
            T.update({(p, st): t for p, t in zip(g['deal_pbn'], tables([deals[ix[p]] for p in g['deal_pbn']], keep=st))})
    print(f'normal tables done {time.time() - t0:.0f}s', flush=True)
    for st, g in trip.groupby('strain'):
        keys = list(zip(g['deal_pbn'], g['side']))
        TS.update({(p, s, st): t for (p, s), t in zip(keys, tables([swapped(deals[ix[p]], s) for p, s in keys], keep=st))})
    print(f'swapped tables done {time.time() - t0:.0f}s', flush=True)
    F = np.zeros((len(df), len(COLS)), np.float32); chk = 0
    for r, (pbn, dec, st, side, dd) in enumerate(zip(df['deal_pbn'], df['declarer'], df['strain'], df['side'], df['dd'])):
        t, ts = T[pbn] if a.alt else T[(pbn, st)], TS[(pbn, side, st)]; den = D[st]; base = t[den, P[dec]]
        chk += int(base == dd)
        right = t[den, P[PARTNER[dec]]]
        alt = [max(t[D[s], P[dec]], t[D[s], P[PARTNER[dec]]]) - base for s in 'SHDCN'] if a.alt else [0] * 5
        sw = ts[den, P[dec]] - base
        F[r] = [right - base, 13 - t[den, P[LHO[dec]]] - base, 13 - t[den, P[RHO[dec]]] - base] + alt + \
               [sw, ts[den, P[PARTNER[dec]]] - right, abs(sw)]
    X = pd.DataFrame(F, index=df.index, columns=COLS)
    if not a.alt: X = X.drop(columns=[c for c in COLS if c.startswith('alt_')])
    if a.walk:
        from multiprocessing import Pool
        jobs = df[['deal_pbn', 'declarer', 'strain']].drop_duplicates()
        with Pool(os.cpu_count()) as pool: Wv = pool.map(walk, list(map(tuple, jobs.values)), chunksize=64)
        Wd = pd.DataFrame(Wv, columns=WCOLS); Wd[['deal_pbn', 'declarer', 'strain']] = jobs.values
        X = X.join(df[['deal_pbn', 'declarer', 'strain']].merge(Wd, how='left').set_index(df.index)[WCOLS])
        print(f'DD-line walks done ({len(jobs)}) {time.time() - t0:.0f}s', flush=True)
    X.to_pickle(os.path.join(a.out, 'ddalt.pkl'))
    print(f'table DD equals clean dd in {chk / len(df):.4f} of rows;  {time.time() - t0:.0f}s')
    print(X.describe().T[['mean', 'std', 'min', 'max']].round(3).to_string())
    print('share nonzero:', (X != 0).mean().round(3).to_dict())

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--pct', type=int, default=15)
    ap.add_argument('--walk', type=int, default=1); ap.add_argument('--alt', type=int, default=0)
    main(ap.parse_args())
