"""Realistic double dummy: cleaning, description, benchmark and neural model on the vugraph tables.

  python dd_suite.py clean     --tables 'DIR/**/tables_*.csv.gz' --out OUT
  python dd_suite.py describe  --out OUT [--labels suit_combination_labels_8.csv]
  python dd_suite.py benchmark --out OUT [--labels ...]
  python dd_suite.py neural    --out OUT [--labels ...] [--epochs 8]

clean     combines the pipeline shards, drops errors, duplicates and recording errors (|actual - DD| >= 5),
          adds groups (NT/trump, contract type, scoring, vulnerability) and a fixed train/test split:
          test_deal = 10% of deals by hash; test_recent = segment ID >= 82000 (newest events).
describe  the DD gap split into lead, declarer play, defender play and claims, by group; opening leads;
          where declarer's DD losses happen (own lead, following suit, discard or ruff); suit bias.
benchmark gradient boosting with early stopping on the residual (actual - DD), scored on both test sets,
          overall and by group.
neural    suit tokens (13 ranks x 4 owners + solver features) -> shared suit encoder -> transformer over the
          four suits and a context token -> heads for the trick residual (main), declarer loss per suit,
          lead suit, whether a killing lead was found, and defender gifts. Scored like the benchmark.
"""
import argparse, glob, hashlib, json, os, sys, time
import numpy as np
import pandas as pd

RANKS = 'AKQJT98765432'
SUITS = 'SHDC'
PARTNER = {'N': 'S', 'S': 'N', 'E': 'W', 'W': 'E'}
LHO = {'N': 'E', 'E': 'S', 'S': 'W', 'W': 'N'}
RHO = {'N': 'W', 'W': 'S', 'S': 'E', 'E': 'N'}
ORDER = ['N', 'E', 'S', 'W']
CLASSES = list(range(-3, 4))


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ------------------------------------------------------------------ clean
def contract_type(level, strain):
    game = (strain == 'N' and level >= 3) or (strain in 'SH' and level >= 4) or (strain in 'DC' and level >= 5)
    return 'grand slam' if level == 7 else 'small slam' if level == 6 else 'game' if game else 'part score'

def decl_vul(vul, declarer):
    v = {'0': 'none', 'o': 'none', '-': 'none', 'n': 'NS', 'e': 'EW', 'b': 'both'}.get(str(vul).strip().lower(), 'unknown')
    if v == 'unknown': return 'unknown'
    side = 'NS' if declarer in 'NS' else 'EW'
    return 'vul' if v in (side, 'both') else 'not vul'

def clean(a):
    files = sorted(glob.glob(a.tables, recursive=True))
    log(len(files), 'shard files')
    parts = []
    for f in files:
        try: parts.append(pd.read_csv(f, low_memory=False))
        except pd.errors.EmptyDataError: pass          # a block whose segments held no table results
    df = pd.concat(parts, ignore_index=True)
    n0 = len(df); log('rows read', n0)
    if 'error' in df: df = df[df['error'].isna()]
    df = df.dropna(subset=['dd', 'tricks', 'deal_pbn'])
    df['resid'] = df['tricks'] - df['dd']
    bad = df['resid'].abs() >= 5
    df = df[~bad]
    key = ['deal_pbn', 'level', 'strain', 'declarer', 'dbl', 'tricks', 'play']
    dup = df.duplicated(subset=key, keep='first')
    df = df[~dup].copy()
    df['nt'] = (df['strain'] == 'N').astype(int)
    df['denom'] = np.where(df['strain'] == 'N', 'NT', np.where(df['strain'].isin(['S', 'H']), 'major', 'minor'))
    df['ctype'] = [contract_type(l, s) for l, s in zip(df['level'], df['strain'])]
    df['scoring_label'] = df['scoring'].map({'I': 'IMPs', 'P': 'matchpoints', 'B': 'board-a-match'}).fillna('other')
    df['decl_vul'] = [decl_vul(v, d) for v, d in zip(df['vul'], df['declarer'])]
    df['need'] = df['level'] + 6
    df['margin'] = df['dd'] - df['need']
    df['has_play'] = (df['n_cards'].fillna(0) >= 2).astype(int)
    h = np.array([int(hashlib.md5(p.encode()).hexdigest()[:8], 16) for p in df['deal_pbn']])
    df['test_deal'] = (h % 10 == 0).astype(int)
    df['test_recent'] = ((df['seg'] >= 82000) & (df['test_deal'] == 0)).astype(int)
    os.makedirs(a.out, exist_ok=True)
    df.reset_index(drop=True).to_pickle(os.path.join(a.out, 'clean.pkl'))
    rep = {'rows_read': n0, 'dropped_error_or_missing': int(n0 - len(df) - int(dup.sum()) - int(bad.sum())),
           'dropped_recording_error': int(bad.sum()), 'dropped_duplicate': int(dup.sum()), 'rows_clean': len(df),
           'segments': int(df['seg'].nunique()), 'deals': int(df['deal_pbn'].nunique()),
           'with_play': int(df['has_play'].sum()), 'test_deal': int(df['test_deal'].sum()), 'test_recent': int(df['test_recent'].sum())}
    for c in ['scoring_label', 'denom', 'ctype', 'decl_vul']:
        rep[c] = df[c].value_counts().to_dict()
    json.dump(rep, open(os.path.join(a.out, 'clean_report.json'), 'w'), indent=1, default=int)
    log(json.dumps(rep, default=int))


# ------------------------------------------------------------------ shared helpers
def load(a):
    return pd.read_pickle(os.path.join(a.out, 'clean.pkl'))

def load_labels(path):
    if not path or not os.path.exists(path): return None
    lab = pd.read_csv(path, keep_default_na=False, na_values=['']).fillna({'N': '', 'S': ''})
    return lab

def add_suit_bias(df, lab):
    if lab is None:
        for s in SUITS: df[f'bias_{s}'] = 0.0
    else:
        b = {f'{n}/{s}': v for n, s, v in zip(lab['N'], lab['S'], lab['bias_exp'])}
        for s in SUITS: df[f'bias_{s}'] = df[f'hold_{s}'].fillna('/').map(b).fillna(0.0)
    B = df[[f'bias_{s}' for s in SUITS]].values
    df['bias_sum'] = B.sum(1); df['bias_max'] = B.max(1)
    df['bias_trump'] = np.select([df['strain'] == s for s in SUITS], [df[f'bias_{s}'] for s in SUITS], 0.0)
    df['bias_side'] = df['bias_sum'] - df['bias_trump']
    return df

def seat_sequence(leader, play, trump):
    seats, lead_seat, trick = [], leader, []
    for c in play:
        seat = ORDER[(ORDER.index(lead_seat) + len(trick)) % 4]
        seats.append(seat); trick.append((seat, c))
        if len(trick) == 4:
            led = trick[0][1][0]
            def key(sc):
                cc = sc[1]; rk = RANKS.index(cc[1])
                return (2, -rk) if trump != 'N' and cc[0] == trump else (1, -rk) if cc[0] == led else (0, 0)
            lead_seat = max(trick, key=key)[0]; trick = []
    return seats


# ------------------------------------------------------------------ describe
def loss_events(row):
    """Each declarer DD loss: trick number, suit, and kind (declarer side's own lead, following suit, discard or ruff)."""
    play = row['play'].split(); v = [int(x) for x in row['dd_trace'].split()]
    dec = row['declarer']; side = {dec, PARTNER[dec]}
    seats = seat_sequence(LHO[dec], play, row['strain'])
    ev = []
    for i in range(2, len(v)):
        d = v[i] - v[i - 1]; k = i - 1                      # card index k
        if d >= 0 or seats[k] not in side: continue
        pos = k % 4; led = play[k - pos][0]
        kind = 'own lead' if pos == 0 else 'following suit' if play[k][0] == led else ('ruff' if play[k][0] == row['strain'] else 'discard')
        ev.append((k // 4 + 1, play[k][0], kind, -d))
    return ev

def describe(a):
    df = load(a); lab = load_labels(a.labels); df = add_suit_bias(df, lab)
    out = os.path.join(a.out, 'describe'); os.makedirs(out, exist_ok=True)
    P = df[df['has_play'] == 1].copy()
    P['claim'] = P['tricks'] - P['v_end']
    groups = [['scoring_label'], ['denom'], ['ctype'], ['denom', 'ctype'], ['scoring_label', 'denom', 'ctype']]
    rows = []
    for g in [[]] + groups:
        it = [((), P)] if not g else P.groupby(g, observed=True)
        for k, x in it:
            if len(x) < 200: continue
            rows.append(dict(group=' / '.join(g) or 'all', value=' / '.join(map(str, k if isinstance(k, tuple) else (k,))) or 'all',
                             n=len(x), lead=x['lead_gain'].mean(), declarer=-x['decl_loss'].mean(), defenders=x['def_gift'].mean(),
                             claims=x['claim'].mean(), net=x['resid'].mean(), share_decl_loss=(x['decl_loss'] > 0).mean(),
                             share_def_gift=(x['def_gift'] > 0).mean(), make_dd=(x['dd'] >= x['need']).mean(), make_real=(x['tricks'] >= x['need']).mean()))
    T = pd.DataFrame(rows); T.to_csv(os.path.join(out, 'dd_gap_by_group.csv'), index=False)
    log('DD gap by group\n' + T.round(3).to_string(index=False))

    # opening lead: how often the lead was a DD-killing one, against picking a card at random
    L = df.dropna(subset=['lead', 'lead_dd']).copy()
    def lead_info(r):
        d = dict(x.split(':') for x in r['lead_dd'].split())
        kill = r['lead'] in d and int(d[r['lead']]) < r['need']
        return kill
    L = L[(L['leads_beating'] > 0) & (L['leads_beating'] < 13)]
    L['killing_lead'] = [lead_info(r) for _, r in L.iterrows()]
    L['random_rate'] = L['leads_beating'] / 13
    L['kb'] = pd.cut(L['leads_beating'], [0, 1, 2, 4, 7, 12], labels=['1', '2', '3-4', '5-7', '8-12'])
    LT = L.groupby(['denom', 'kb'], observed=True).agg(n=('killing_lead', 'size'), found=('killing_lead', 'mean'), random=('random_rate', 'mean')).reset_index()
    LT.to_csv(os.path.join(out, 'leads.csv'), index=False)
    log('Killing lead found, by number of killing cards (of 13)\n' + LT.round(3).to_string(index=False))

    # where declarer loses tricks
    E = []
    for _, r in P.dropna(subset=['dd_trace', 'play']).iterrows():
        for t, s, kind, n in loss_events(r):
            E.append((r['denom'], r['ctype'], t, s == r['strain'], kind, n))
    E = pd.DataFrame(E, columns=['denom', 'ctype', 'trick', 'trump_suit', 'kind', 'tricks'])
    K = E.groupby(['denom', 'kind'])['tricks'].sum().unstack(fill_value=0)
    K = K.div(K.sum(1), axis=0); K.to_csv(os.path.join(out, 'declarer_loss_kind.csv'))
    log('Kind of declarer DD loss (share of lost tricks)\n' + K.round(3).to_string())
    E.groupby('trick')['tricks'].sum().div(E['tricks'].sum()).to_csv(os.path.join(out, 'declarer_loss_by_trick.csv'))

    # suit bias against declarer loss in that suit, at scale
    if lab is not None:
        long = pd.concat([pd.DataFrame({'bias': P[f'bias_{s}'], 'loss': P[f'decl_loss_{s}'], 'trump': P['strain'] == s, 'denom': P['denom']}) for s in SUITS])
        long['b'] = pd.cut(long['bias'], [-0.01, 0.02, 0.1, 0.2, 0.35, 0.6, 1.0])
        SB = long.groupby(['denom', 'trump', 'b'], observed=True)['loss'].agg(['size', 'mean']).reset_index()
        SB.to_csv(os.path.join(out, 'suit_bias_vs_loss.csv'), index=False)
        slope = np.polyfit(long['bias'], long['loss'], 1)
        log(f'per suit: declarer DD loss = {slope[1]:.3f} + {slope[0]:.3f} x suit bias (n={len(long)})')
        # holdings ranked by real declarer loss vs theory
        H = pd.concat([pd.DataFrame({'holding': P[f'hold_{s}'], 'bias': P[f'bias_{s}'], 'loss': P[f'decl_loss_{s}'], 'trump': P['strain'] == s}) for s in SUITS])
        HR = H[~H['trump']].groupby('holding').agg(n=('loss', 'size'), real_loss=('loss', 'mean'), theory_bias=('bias', 'first'))
        HR = HR[HR['n'] >= 200].sort_values('real_loss', ascending=False)
        HR.to_csv(os.path.join(out, 'holdings_real_vs_theory.csv'))
        log('Side-suit holdings with the highest real declarer loss\n' + HR.head(15).round(3).to_string())


# ------------------------------------------------------------------ scoring helpers
def p_make(P, dd, need):
    c = np.array(CLASSES)
    return np.array([P[i][dd[i] + c >= need[i]].sum() for i in range(len(dd))])

def score(P, d):
    y = d['resid'].clip(-3, 3).astype(int).values + 3
    Pn = np.clip(P, 1e-6, 1); Pn = Pn / Pn.sum(1, keepdims=True)
    ll = -np.mean(np.log(Pn[np.arange(len(y)), y]))
    made = (d['tricks'] >= d['need']).values.astype(float)
    br = np.mean((p_make(Pn, d['dd'].values, d['need'].values) - made) ** 2)
    rmse = np.sqrt(np.mean((d['tricks'].values - (d['dd'].values + Pn @ np.array(CLASSES))) ** 2))
    return dict(n=len(d), log_loss=ll, brier=br, rmse=rmse)

def score_table(P, d, name):
    rows = [dict(model=name, test=t, group='all', **score(P[m], d[m])) for t, m in
            [('deal', d['test_deal'].values == 1), ('recent', d['test_recent'].values == 1)]]
    for g in ['denom', 'ctype', 'scoring_label']:
        for val in d[g].unique():
            m = (d['test_deal'].values == 1) & (d[g].values == val)
            if m.sum() >= 500: rows.append(dict(model=name, test='deal', group=f'{g}={val}', **score(P[m], d[m])))
    return pd.DataFrame(rows)

def dd_only_scores(d):
    made = (d['tricks'] >= d['need']).values.astype(float)
    return dict(brier=np.mean(((d['dd'] >= d['need']).values.astype(float) - made) ** 2),
                rmse=np.sqrt(np.mean((d['tricks'] - d['dd']).values ** 2)))


# ------------------------------------------------------------------ benchmark
BASE = ['level', 'nt', 'dbl', 'margin', 'dd', 'leads_beating']

def benchmark(a):
    from sklearn.ensemble import HistGradientBoostingClassifier
    df = add_suit_bias(load(a), load_labels(a.labels))
    df['major'] = (df['denom'] == 'major').astype(int)
    df['imps'] = (df['scoring_label'] == 'IMPs').astype(int); df['mp'] = (df['scoring_label'] == 'matchpoints').astype(int)
    df['vul'] = (df['decl_vul'] == 'vul').astype(int)
    feats = BASE + ['major', 'imps', 'mp', 'vul', 'bias_sum', 'bias_trump', 'bias_side', 'bias_max']
    tr = df[(df['test_deal'] == 0) & (df['test_recent'] == 0)]
    if len(tr) > a.max_train: tr = tr.sample(a.max_train, random_state=0)
    te = df[(df['test_deal'] == 1) | (df['test_recent'] == 1)].reset_index(drop=True)
    out = []
    for name, fs in [('benchmark without suit bias', BASE + ['major', 'imps', 'mp', 'vul']), ('benchmark with suit bias', feats)]:
        m = HistGradientBoostingClassifier(max_iter=1000, learning_rate=0.05, max_depth=6, min_samples_leaf=200,
                                           early_stopping=True, validation_fraction=0.1, n_iter_no_change=30, random_state=0)
        t0 = time.time(); m.fit(tr[fs], tr['resid'].clip(-3, 3).astype(int)); log(name, 'fitted in', round(time.time() - t0), 's,', m.n_iter_, 'iterations')
        P = np.zeros((len(te), 7)); P[:, [c + 3 for c in m.classes_]] = m.predict_proba(te[fs])
        out.append(score_table(P, te, name))
    S = pd.concat(out); dd0 = dd_only_scores(te[te['test_deal'] == 1])
    S.to_csv(os.path.join(a.out, 'benchmark_scores.csv'), index=False)
    log(f"DD alone on deal test set: Brier {dd0['brier']:.4f}, RMSE {dd0['rmse']:.3f}")
    log('\n' + S.round(4).to_string(index=False))


# ------------------------------------------------------------------ neural
def encode(df, lab):
    """Suit tokens: for each suit, 13 ranks x 4 owners (declarer, LHO, dummy, RHO) + trump flag + solver features."""
    n = len(df); X = np.zeros((n, 4, 13 * 4 + 1), np.float32)
    rel = {'decl': 0, 'lho': 1, 'dummy': 2, 'rho': 3}
    for i, (pbn, dec, st) in enumerate(zip(df['deal_pbn'].values, df['declarer'].values, df['strain'].values)):
        hands = dict(zip(['S', 'W', 'N', 'E'], pbn[2:].split(' ')))
        owner = {dec: 0, LHO[dec]: 1, PARTNER[dec]: 2, RHO[dec]: 3}
        for seat, hstr in hands.items():
            o = owner[seat]
            for si, part in enumerate(hstr.split('.')):
                for ch in part: X[i, si, RANKS.index(ch) * 4 + o] = 1
        if st != 'N': X[i, SUITS.index(st), -1] = 1
    F = np.zeros((n, 4, 12), np.float32)                       # solver features per suit
    if lab is not None:
        cols = ['dd_exp', 'sd_exp', 'bias_exp', 'max_gap'] + [f'gap_p{k}' for k in range(1, 9)]
        L = lab.set_index(lab['N'] + '/' + lab['S'])[cols].fillna(0.0)
        for si, s in enumerate(SUITS):
            F[:, si, :] = L.reindex(df[f'hold_{s}'].fillna('/').values).fillna(0.0).values.astype(np.float32)
    C = np.column_stack([df['level'], df['nt'], (df['denom'] == 'major'), df['dbl'], df['dd'] / 13, df['margin'] / 3,
                         df['leads_beating'] / 13, df['scoring_label'] == 'IMPs', df['scoring_label'] == 'matchpoints',
                         df['decl_vul'] == 'vul']).astype(np.float32)
    return np.concatenate([X, F], axis=2), C

def neural(a):
    import torch, torch.nn as nn, torch.nn.functional as Fn
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; log('device', dev)
    df = load(a); lab = load_labels(a.labels); df = add_suit_bias(df, lab)
    if a.max_rows and len(df) > a.max_rows: df = df.sample(a.max_rows, random_state=0)
    df = df.reset_index(drop=True)
    t0 = time.time(); S, C = encode(df, lab); log('encoded', S.shape, 'in', round(time.time() - t0), 's')
    y = (df['resid'].clip(-3, 3).astype(int) + 3).values
    play = df['has_play'].values.astype(np.float32)
    yloss = np.clip(df[[f'decl_loss_{s}' for s in SUITS]].fillna(0).values, 0, 2).astype(np.int64)
    ylead = df['lead'].fillna('X').str[0].map({s: i for i, s in enumerate(SUITS)}).fillna(-1).astype(int).values
    ygift = np.clip(df['def_gift'].fillna(0).values, 0, 2).astype(np.int64)
    tr = np.where((df['test_deal'] == 0) & (df['test_recent'] == 0))[0]
    te = np.where((df['test_deal'] == 1) | (df['test_recent'] == 1))[0]

    class Net(nn.Module):
        def __init__(s, din, dc, d=128):
            super().__init__()
            s.suit = nn.Sequential(nn.Linear(din, d), nn.GELU(), nn.Linear(d, d))      # shared suit encoder
            s.ctx = nn.Sequential(nn.Linear(dc, d), nn.GELU(), nn.Linear(d, d))
            s.pos = nn.Parameter(torch.zeros(5, d))
            s.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, batch_first=True, norm_first=True), 3)
            s.h_res = nn.Linear(d, 7); s.h_loss = nn.Linear(d, 3); s.h_lead = nn.Linear(d, 1); s.h_gift = nn.Linear(d, 3)
        def forward(s, xs, xc):
            t = torch.cat([s.ctx(xc).unsqueeze(1), s.suit(xs)], 1) + s.pos
            h = s.tf(t)
            return s.h_res(h[:, 0]), s.h_loss(h[:, 1:]), s.h_lead(h[:, 1:]).squeeze(-1), s.h_gift(h[:, 0])

    net = Net(S.shape[2], C.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    T = lambda arr, idx: torch.from_numpy(arr[idx]).to(dev)
    nb = int(np.ceil(len(tr) / a.batch)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * nb)
    va = tr[np.random.default_rng(0).random(len(tr)) < 0.03]; trn = np.setdiff1d(tr, va)
    def predict(idx):
        net.eval(); out = []
        with torch.no_grad():
            for b in range(0, len(idx), 8192):
                j = idx[b:b + 8192]; out.append(Fn.softmax(net(T(S, j), T(C, j))[0], -1).cpu().numpy())
        net.train(); return np.concatenate(out)
    best, best_state = 9e9, None
    for ep in range(a.epochs):
        perm = np.random.default_rng(ep).permutation(trn); tot = 0
        for b in range(0, len(perm), a.batch):
            j = perm[b:b + a.batch]
            res, loss_s, lead_s, gift = net(T(S, j), T(C, j))
            l = Fn.cross_entropy(res, T(y, j))
            pm = T(play, j)
            l_loss = (Fn.cross_entropy(loss_s.reshape(-1, 3), T(yloss, j).reshape(-1), reduction='none').reshape(-1, 4).mean(1) * pm).mean()
            l_gift = (Fn.cross_entropy(gift, T(ygift, j), reduction='none') * pm).mean()
            yl = T(ylead, j); ml = yl >= 0
            l_lead = Fn.cross_entropy(lead_s[ml], yl[ml]) if ml.any() else 0
            L_ = l + a.aux * (l_loss + l_gift + l_lead)
            opt.zero_grad(); L_.backward(); opt.step(); sched.step(); tot += float(l)
        Pv = predict(va); v = score(Pv, df.iloc[va])['log_loss']
        log(f'epoch {ep + 1}: train residual loss {tot / nb:.4f}, validation log loss {v:.4f}')
        if v < best: best, best_state = v, {k: x.detach().clone() for k, x in net.state_dict().items()}
    net.load_state_dict(best_state)
    torch.save(best_state, os.path.join(a.out, 'neural_model.pt'))
    S_ = score_table(predict(te), df.iloc[te].reset_index(drop=True), 'neural model')
    S_.to_csv(os.path.join(a.out, 'neural_scores.csv'), index=False)
    log('\n' + S_.round(4).to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['clean', 'describe', 'benchmark', 'neural'])
    ap.add_argument('--tables', default='data/tables/*.csv.gz'); ap.add_argument('--out', default='suite')
    ap.add_argument('--labels', default=None)
    ap.add_argument('--max_train', type=int, default=3_000_000); ap.add_argument('--max_rows', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=8); ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--aux', type=float, default=0.3)
    a = ap.parse_args()
    {'clean': clean, 'describe': describe, 'benchmark': benchmark, 'neural': neural}[a.step](a)
