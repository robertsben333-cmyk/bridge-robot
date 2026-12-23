# Per suit: what the single dummy line takes on the actual East/West layout (table from suitlayout8.py)
#   0  dd - sd_exp on this layout    1  1 - hit(dd)    2  1 - hit(dd - 1)    3  sd_exp here - sd_exp over all layouts
import os, sys
import numpy as np

HON8 = 'AKQJT98'; PARTNER = {'N': 'S', 'S': 'N', 'E': 'W', 'W': 'E'}; LHO = {'N': 'E', 'E': 'S', 'S': 'W', 'W': 'N'}
RHO = {v: k for k, v in LHO.items()}; TAB = {}

def sstr(r): return ''.join(x for x in HON8 if x in r) + 'x' * sum(1 for x in r if x not in HON8)

def layout_features(df, path, lab=None):
    if path not in TAB:
        z = np.load(path); TAB[path] = ({k: i for i, k in enumerate(z['key'].tolist())}, z['feat'])
    ix, feat = TAB[path]
    prior = {} if lab is None else {f'{n}/{s}': v for n, s, v in zip(lab['N'], lab['S'], lab['sd_exp'])}
    F = np.zeros((len(df), 4, 4), np.float32)
    for i, (pbn, dec) in enumerate(zip(df['deal_pbn'].values, df['declarer'].values)):
        H = dict(zip(['S', 'W', 'N', 'E'], [h.split('.') for h in pbn[2:].split(' ')]))
        for si in range(4):
            a, b = sstr(H[dec][si]), sstr(H[PARTNER[dec]][si])
            hi, lo = sorted([a, b], key=lambda x: (len(x), x), reverse=True)
            # the table's East plays after its North (the longer hand): declarer's LHO when declarer is the longer hand
            e = sstr(H[LHO[dec]][si]) if hi == a else sstr(H[RHO[dec]][si])
            j = ix.get(f'{hi}/{lo}/{e}')
            if j is not None:
                dd, sd, h0, h1 = feat[j]; F[i, si] = (dd - sd, 1 - h0, 1 - h1, sd - prior.get(f'{hi}/{lo}', sd))
    return F

def check(out, table, labels, tag, other=''):
    import pandas as pd
    from dd_suite import load_labels, p_make
    df = pd.read_pickle(os.path.join(out, 'clean.pkl')); z = np.load(os.path.join(out, 'phase3', f'pred_{tag}.npz'))
    d = df.loc[z['row']]; keep = d['test_deal'].values == 1; d = d[keep]; P = z['P'][keep]
    F = layout_features(d, table, load_labels(labels)); need, dd = d['need'].values.astype(int), d['dd'].values.astype(int)
    T = pd.DataFrame(dict(margin=np.clip(dd - need, -2, 3), miss=F[:, :, 1].max(1), loss=F[:, :, 0].sum(1),
                          made=(d['tricks'].values >= need).astype(float), pred=p_make(P, dd, need)))
    cols = dict(n=('made', 'size'), made=('made', 'mean'), predicted=('pred', 'mean'))
    if other and os.path.exists(other):
        zo = np.load(other); po = dict(zip(zo['row'].tolist(), zo['P']))
        if all(r in po for r in d.index):
            T['other'] = p_make(np.stack([po[r] for r in d.index]), dd, need); cols['predicted_v8_auction'] = ('other', 'mean')
    T['line'] = pd.cut(T['miss'], [-0.01, 0.01, 0.99, 1.01], labels=['hits', 'mixed', 'misses'])
    T['lost'] = pd.cut(T['loss'], [-0.01, 0.01, 0.5, 1.0, 9], labels=['0', '0-0.5', '0.5-1', '>1'])
    print('LAYOUT CHECK', tag, ': deal test set,', len(T), 'table results')
    print('by DD margin and whether the single dummy line gets the DD tricks in every suit on this layout:')
    A = T.groupby(['margin', 'line'], observed=True).agg(**cols); print(A.round(3).to_string())
    print('by DD margin and summed tricks the single dummy line loses on this layout:')
    print(T[T.margin.between(0, 1)].groupby(['margin', 'lost'], observed=True).agg(**cols).round(3).to_string())
    A.reset_index().to_csv(os.path.join(out, 'phase3', f'layout_check_{tag}.csv'), index=False)

if __name__ == '__main__':
    check(*sys.argv[1:6])
