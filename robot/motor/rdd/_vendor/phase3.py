"""Phase 3 of the realistic double dummy model: auction encoder, card-level lead head, longer training, checks.

  python phase3.py --out OUT --labels LABELS --auction 0 --epochs 30 --tag no_auction --baselines 1
  python phase3.py --out OUT --labels LABELS --auction 1 --epochs 30 --tag auction

Reads OUT/clean.pkl made by `dd_suite.py clean`. Writes, per tag, into OUT/phase3/:
  scores_TAG.csv       residual scores (log loss, Brier on making, RMSE) on both test sets, overall and by group
  lead_TAG.csv         lead head: card and suit accuracy, log loss, and whether the predicted chance of a killing
                       lead matches how often the leader found one, by NT/trump and number of killing cards
  checks_TAG.json      training curve, settings, and (without auction) the suit-swap invariance check
  model_TAG.pt         trained weights
  pred_TAG.npz         test-set predictions: residual distribution, per-suit expected declarer loss, lead card
                       probabilities, row index into clean.pkl (for the phase 4 analysis)
  baseline_level.csv   (with --baselines 1) DD plus a fixed residual distribution per level, denomination and scoring

The model without auction has no suit identity: suit tokens differ only by their cards and the trump flag, so
swapping two non-trump suits must leave the prediction unchanged (checked). With auction, suits and bids share a
strain identity, so calls can attend to the suit they name.
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
from dd_suite import (log, load, load_labels, add_suit_bias, encode, score, score_table, dd_only_scores, p_make,
                      SUITS, RANKS, ORDER, CLASSES, PARTNER, LHO, RHO)

STRAIN_IX = {s: i for i, s in enumerate(SUITS)}; STRAIN_IX['N'] = 4
L_MAX = 40          # calls kept per auction (the last 40; almost every auction is shorter)
N_CALL = 40         # 0 pad, 1 pass, 2 double, 3 redouble, 4..38 bids, 39 anything else


def encode_auction(df):
    n = len(df); call = np.zeros((n, L_MAX), np.int16); seat = np.zeros((n, L_MAX), np.int8)
    for i, (auc, dealer, dec) in enumerate(zip(df['auction'].values, df['dealer'].values, df['declarer'].values)):
        if not isinstance(auc, str) or dealer not in ORDER or dec not in ORDER: continue
        toks = auc.split(); off = max(0, len(toks) - L_MAX); d0, dc = ORDER.index(dealer), ORDER.index(dec)
        for k, t in enumerate(toks[off:]):
            t = t.upper()
            if t == 'P': c = 1
            elif t in ('D', 'X'): c = 2
            elif t in ('R', 'XX'): c = 3
            elif len(t) == 2 and t[0] in '1234567' and t[1] in STRAIN_IX: c = 4 + (int(t[0]) - 1) * 5 + STRAIN_IX[t[1]]
            else: c = 39
            call[i, k] = c; seat[i, k] = (d0 + off + k - dc) % 4      # 0 declarer, 1 LHO, 2 dummy, 3 RHO
    return call, seat


def encode_lead(df, S):
    """Lead card index (suit * 13 + rank) or -1; which of the 52 cards beat the contract; leader's cards; declarer's DD
    tricks after each lead (-1 where unknown)."""
    n = len(df); ylead = np.full(n, -1, np.int64); kill = np.zeros((n, 52), bool); ddl = np.full((n, 52), -1, np.int16)
    held = np.zeros((n, 52), bool)
    for si in range(4):
        for r in range(13): held[:, si * 13 + r] = S[:, si, r * 4 + 1] > 0      # owner 1 = LHO = opening leader
    need = df['need'].values
    for i, (lead, ldd) in enumerate(zip(df['lead'].values, df['lead_dd'].values)):
        if isinstance(lead, str) and len(lead) >= 2 and lead[0] in STRAIN_IX and lead[0] != 'N' and lead[1] in RANKS:
            j = SUITS.index(lead[0]) * 13 + RANKS.index(lead[1])
            if held[i, j]: ylead[i] = j
        if isinstance(ldd, str):
            for item in ldd.split():
                c, _, v = item.partition(':')
                if len(c) == 2 and c[0] in SUITS and c[1] in RANKS and v.isdigit():
                    jj = SUITS.index(c[0]) * 13 + RANKS.index(c[1]); ddl[i, jj] = int(v)
                    if int(v) < need[i]: kill[i, jj] = True
    return ylead, kill & held, held, ddl


def level_baseline(df, tr, te):
    """DD plus a fixed residual distribution per level, denomination and scoring, learned on the training rows."""
    y = df['resid'].clip(-3, 3).astype(int).values + 3
    key = df['level'].astype(str) + '|' + df['denom'] + '|' + df['scoring_label']
    tab = {}
    for k, g in pd.Series(y[tr]).groupby(key.values[tr]):
        cnt = np.bincount(g.values, minlength=7) + 1.0; tab[k] = cnt / cnt.sum()
    glob_ = np.bincount(y[tr], minlength=7) + 1.0; glob_ /= glob_.sum()
    return np.stack([tab.get(k, glob_) for k in key.values[te]])


def plan_features(df):
    """Winners and losers per deal. Per suit: declaring side's top tricks (consecutive top cards from the ace, capped at
    the longer hand), defenders' top tricks (capped at their longer hand, and in a side suit of a trump contract at the
    shorter of declarer and dummy), longer and shorter declaring hand. Per deal: sure winners, tricks still to develop,
    defenders' top tricks, and defenders' top tricks minus the tricks they need to beat the contract."""
    n = len(df); Sx = np.zeros((n, 4, 4), np.float32); Cx = np.zeros((n, 4), np.float32)
    R = RANKS
    for i, (pbn, dec, tr, need) in enumerate(zip(df['deal_pbn'].values, df['declarer'].values, df['strain'].values, df['need'].values)):
        H = dict(zip(['S', 'W', 'N', 'E'], [h.split('.') for h in pbn[2:].split(' ')]))
        a_, b_, x_, y_ = H[dec], H[PARTNER[dec]], H[LHO[dec]], H[RHO[dec]]
        sure = dtop = 0
        for si in range(4):
            a, b, x, y = a_[si], b_[si], x_[si], y_[si]; ab, xy = a + b, x + y
            t = 0
            for r in R:
                if r in ab: t += 1
                else: break
            u = 0
            for r in R:
                if r in xy: u += 1
                else: break
            ts = min(t, max(len(a), len(b))); cap = max(len(x), len(y))
            if tr != 'N' and SUITS[si] != tr: cap = min(cap, min(len(a), len(b)))
            us = min(u, cap); sure += ts; dtop += us
            Sx[i, si] = (ts / 13, us / 13, max(len(a), len(b)) / 13, min(len(a), len(b)) / 13)
        Cx[i] = (sure / 13, (need - sure) / 13, dtop / 13, (dtop - (14 - need)) / 13)
    return Sx, Cx


HCP = {'A': 4, 'K': 3, 'Q': 2, 'J': 1}
IMP_STEPS = [20, 50, 90, 130, 170, 220, 270, 320, 370, 430, 500, 600, 750, 900, 1100, 1300, 1500, 1750, 2000, 2250, 2500, 3000, 3500, 4000]


def dup_score(level, strain, dbl, vul, tricks):
    """Duplicate score for declarer (vul True/False, dbl 0/1/2)."""
    need = level + 6
    if tricks >= need:
        per = 20 if strain in 'DC' else 30
        base = per * level + (10 if strain == 'N' else 0)
        base *= (1, 2, 4)[dbl]
        sc = base + (((500 if vul else 300) if base >= 100 else 50))
        if level == 6: sc += 750 if vul else 500
        if level == 7: sc += 1500 if vul else 1000
        over = tricks - need
        sc += over * per if dbl == 0 else over * (200 if vul else 100) * dbl
        return sc + 50 * dbl
    u = need - tricks
    if dbl == 0: return -u * (100 if vul else 50)
    pen = 200 + 300 * (u - 1) if vul else 100 + 200 * min(u - 1, 2) + 300 * max(u - 3, 0)
    return -pen * dbl


def imps(diff):
    return np.searchsorted(np.array(IMP_STEPS), np.abs(diff), side='right')


def imp_errors(dists, d):
    """Mean IMPs between the score of the most likely trick count and the actual score; DD is its own point estimate."""
    vul = (d['decl_vul'] == 'vul').values; lv, st, db = d['level'].values.astype(int), d['strain'].values, d['dbl'].values.astype(int)
    dd, tr = d['dd'].values.astype(int), d['tricks'].values.astype(int)
    S = np.array([[dup_score(lv[i], st[i], min(db[i], 2), vul[i], t) for t in range(14)] for i in range(len(d))], float)
    act = S[np.arange(len(d)), tr]
    out = {'DD': float(imps(S[np.arange(len(d)), dd] - act).mean())}
    for name, P in dists.items():
        T = np.zeros((len(d), 14))
        for c in range(7): np.add.at(T, (np.arange(len(d)), np.clip(dd + c - 3, 0, 13)), P[:, c])
        out[name] = float(imps(S[np.arange(len(d)), T.argmax(1)] - act).mean())      # most likely trick count
    return out


def complexity_features(df, ddl, held):
    """Deterministic measures of how hard the deal is to play and defend.
    Per suit (8): declaring side's length, longest and shortest defender, declaring side stopper (A, Kx, Qxx, Jxxx),
    defenders' stopper, finesse gaps (missing top-five honours between the declaring side's highest and lowest),
    a defender void or singleton, a declarer or dummy void or singleton.
    Per deal (14): HCP of declarer, dummy, leader and partner; trump fit; longest defender trump holding; unstopped suits
    in NT; losing trick count of the declaring side; spread, number of distinct values and standard deviation of DD over
    the leader's possible leads; technique tricks (DD minus top and length winners); suits with suit bias above 0.25;
    era (segment id)."""
    n = len(df); Sx = np.zeros((n, 4, 8), np.float32); Cx = np.zeros((n, 14), np.float32)
    def stop(h): return ('A' in h) or ('K' in h and len(h) >= 2) or ('Q' in h and len(h) >= 3) or ('J' in h and len(h) >= 4)
    def ltc(h): return min(len(h), 3) - sum(1 for r in 'AKQ'[:min(len(h), 3)] if r in h[:3])
    B = df[[f'bias_{s}' for s in SUITS]].values if 'bias_S' in df else np.zeros((n, 4))
    for i, (pbn, dec, trs, dd) in enumerate(zip(df['deal_pbn'].values, df['declarer'].values, df['strain'].values, df['dd'].values)):
        H = dict(zip(['S', 'W', 'N', 'E'], [h.split('.') for h in pbn[2:].split(' ')]))
        a_, b_, x_, y_ = H[dec], H[PARTNER[dec]], H[LHO[dec]], H[RHO[dec]]
        unstopped = lt = top = lenw = 0; fit = deftr = 0
        for si in range(4):
            a, b, x, y = a_[si], b_[si], x_[si], y_[si]; ab = a + b
            md, nd = max(len(x), len(y)), min(len(x), len(y))
            ds, fs = stop(a) or stop(b), stop(x) or stop(y)
            hon = [k for k, r in enumerate('AKQJT') if r in ab]
            gaps = (hon[-1] - hon[0] + 1 - len(hon)) if hon else 0
            Sx[i, si] = (len(ab) / 13, md / 13, nd / 13, ds, fs, gaps / 3, nd <= 1, min(len(a), len(b)) <= 1)
            unstopped += not ds; lt += ltc(a) + ltc(b)
            t = next((k for k, r in enumerate(RANKS) if r not in ab), 13); top += min(t, max(len(a), len(b)))
            lenw += max(0, max(len(a), len(b)) - md) if t >= 1 else 0
            if SUITS[si] == trs: fit, deftr = len(ab), md
        hp = [sum(HCP.get(c, 0) for c in ''.join(h)) for h in (a_, b_, x_, y_)]
        v = ddl[i][held[i] & (ddl[i] >= 0)]
        spread, ndist, sd = (float(v.max() - v.min()), len(np.unique(v)), float(v.std())) if len(v) else (0.0, 0, 0.0)
        Cx[i] = (hp[0] / 10, hp[1] / 10, hp[2] / 10, hp[3] / 10, fit / 13, deftr / 13, (unstopped / 4) if trs == 'N' else 0,
                 lt / 24, spread / 6, ndist / 6, sd / 2, (dd - min(13, top + lenw)) / 13, (B[i] > 0.25).sum() / 4, df['seg'].values[i] / 88000)
    return Sx, Cx


def main(a):
    import torch, torch.nn as nn, torch.nn.functional as Fn
    torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; log('device', dev, 'auction', a.auction, 'tag', a.tag)
    od = os.path.join(a.out, 'phase3'); os.makedirs(od, exist_ok=True)
    df = load(a); lab = load_labels(a.labels); df = add_suit_bias(df, lab)
    if a.max_rows and len(df) > a.max_rows: df = df.sample(a.max_rows, random_state=0)
    rowid = df.index.values; df = df.reset_index(drop=True)
    t0 = time.time(); S, C = encode(df, lab); AC, AS = encode_auction(df); ylead, kill, held, ddl = encode_lead(df, S)
    if a.plan:
        Sx, Cx = plan_features(df); S = np.concatenate([S, Sx], 2); C = np.concatenate([C, Cx], 1)
    if a.cx:
        Sx2, Cx2 = complexity_features(df, ddl, held); S = np.concatenate([S, Sx2], 2); C = np.concatenate([C, Cx2], 1)
    if a.lead_mix:      # per suit: DD after leading each of the leader's cards, relative to the contract
        okl = held & (ddl >= 0); Lx = np.where(okl, (ddl - df['need'].values[:, None]) / 3.0, 0).astype(np.float32)
        S = np.concatenate([S, Lx.reshape(-1, 4, 13)], 2)
    log('encoded', S.shape, 'auctions', AC.shape, 'in', round(time.time() - t0), 's; lead known', int((ylead >= 0).sum()))
    y = (df['resid'].clip(-3, 3).astype(int) + 3).values
    play = df['has_play'].values.astype(np.float32)
    yloss = np.clip(df[[f'decl_loss_{s}' for s in SUITS]].fillna(0).values, 0, 2).astype(np.int64)
    ygift = np.clip(df['def_gift'].fillna(0).values, 0, 2).astype(np.int64)
    tr = np.where((df['test_deal'] == 0) & (df['test_recent'] == 0))[0]
    te = np.where((df['test_deal'] == 1) | (df['test_recent'] == 1))[0]
    dte = df.iloc[te].reset_index(drop=True)

    if a.baselines:
        B = score_table(level_baseline(df, tr, te), dte, 'DD + level correction')
        B.to_csv(os.path.join(od, 'baseline_level.csv'), index=False); log('\n' + B.round(4).to_string(index=False))

    G = lambda arr: torch.from_numpy(np.ascontiguousarray(arr).copy()).to(dev)
    gS, gC, gy, gplay, gyl, gyg = G(S), G(C), G(y), G(play), G(yloss), G(ygift)
    gAC, gAS, glead, gheld = G(AC.astype(np.int64)), G(AS.astype(np.int64)), G(ylead), G(held)
    gddl, gtricks, gdd = G(ddl.astype(np.int64)), G(df['tricks'].values.astype(np.int64)), G(df['dd'].values.astype(np.int64))
    gvalid = gheld & (gddl >= 0)

    class Net(nn.Module):
        def __init__(s, din, dc, d, auction):
            super().__init__(); s.auction = auction
            s.suit = nn.Sequential(nn.Linear(din, d), nn.GELU(), nn.Linear(d, d))      # shared suit encoder
            s.ctx = nn.Sequential(nn.Linear(dc, d), nn.GELU(), nn.Linear(d, d))
            s.typ = nn.Parameter(torch.zeros(4, d))                                    # ctx, suit, auction start, call
            if auction:
                s.sid = nn.Embedding(5, d)                                             # strain identity S H D C N
                s.call = nn.Embedding(N_CALL, d, padding_idx=0); s.seat = nn.Embedding(4, d); s.cpos = nn.Embedding(L_MAX, d)
            s.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, a.heads, 4 * d, 0.1, batch_first=True, norm_first=True),
                                         a.layers, enable_nested_tensor=False)
            s.h_res = nn.Linear(d, 7); s.h_loss = nn.Linear(d, 3); s.h_lead = nn.Linear(d, 13); s.h_gift = nn.Linear(d, 3)
            s.h_cond = nn.Linear(d, 13 * 7)                                            # tricks after each lead, relative to DD after it
        def forward(s, xs, xc, ac=None, ase=None):
            B_ = xs.shape[0]
            tc = (s.ctx(xc) + s.typ[0]).unsqueeze(1); tsu = s.suit(xs) + s.typ[1]
            seq, mask = [tc, tsu], None
            if s.auction:
                tsu = tsu + s.sid.weight[:4]; seq[1] = tsu
                L = int(max(1, (ac > 0).sum(1).max().item())); ac, ase = ac[:, :L], ase[:, :L]
                bid = (ac >= 4) & (ac <= 38); strain = torch.where(bid, (ac - 4) % 5, torch.zeros_like(ac))
                pos = torch.arange(L, device=ac.device).expand(B_, L)
                tcall = s.call(ac) + s.seat(ase) + s.cpos(pos) + s.typ[3] + s.sid(strain) * bid.unsqueeze(-1)
                seq += [s.typ[2].expand(B_, 1, -1), tcall]
                mask = torch.cat([torch.zeros(B_, 6, dtype=torch.bool, device=ac.device), ac == 0], 1)
            h = s.tf(torch.cat(seq, 1), src_key_padding_mask=mask)
            return (s.h_res(h[:, 0]), s.h_loss(h[:, 1:5]), s.h_lead(h[:, 1:5]).reshape(B_, 52), s.h_gift(h[:, 0]),
                    s.h_cond(h[:, 1:5]).reshape(B_, 52, 7))

    net = Net(S.shape[2], C.shape[1], a.d, a.auction).to(dev)
    log('parameters', sum(p.numel() for p in net.parameters()))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    va = tr[np.random.default_rng(0).random(len(tr)) < 0.03]; trn = np.setdiff1d(tr, va)
    nb = int(np.ceil(len(trn) / a.batch)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * nb)
    def run(j):
        j = torch.from_numpy(j).to(dev)
        return net(gS[j], gC[j], gAC[j], gAS[j]) if a.auction else net(gS[j], gC[j])
    def mixture(pres, lead_s, cond, jj):
        """Residual distribution averaged over leads: P(lead) from the lead head times P(tricks | lead) from h_cond.
        Also the lead-weighted DD alone (each lead gives exactly its DD result). Boards without a lead table keep pres."""
        v = gvalid[jj]; p = Fn.softmax(lead_s.masked_fill(~v, -1e9), -1) * v; has = v.any(1)
        off = (gddl[jj] - gdd[jj].unsqueeze(1)).clamp(-6, 6)
        cls = (off.unsqueeze(-1) + torch.arange(7, device=dev) - 3).clamp(-3, 3) + 3
        q = Fn.softmax(cond, -1)
        pm = torch.zeros(len(jj), 7, device=dev).scatter_add_(1, cls.reshape(len(jj), -1), (p.unsqueeze(-1) * q).reshape(len(jj), -1))
        pl = torch.zeros(len(jj), 7, device=dev).scatter_add_(1, cls[:, :, 3], p)
        pm = torch.where(has.unsqueeze(1), pm, pres); pl = torch.where(has.unsqueeze(1), pl, pres)
        return pm, pl
    def predict(idx, xs_override=None):
        net.eval(); P, Lo, Le, PM, PL = [], [], [], [], []
        with torch.no_grad():
            for b in range(0, len(idx), 8192):
                j = idx[b:b + 8192]
                if xs_override is not None:
                    jj = torch.from_numpy(j).to(dev); out = net(xs_override[b:b + 8192], gC[jj])
                else: out = run(j)
                res, loss_s, lead_s, _, cond = out
                P.append(Fn.softmax(res, -1).cpu().numpy())
                Lo.append((Fn.softmax(loss_s, -1) * torch.arange(3, device=dev)).sum(-1).cpu().numpy())
                jj = torch.from_numpy(j).to(dev)
                Le.append(Fn.softmax(lead_s.masked_fill(~gheld[jj], -1e9), -1).cpu().numpy().astype(np.float16))
                pm, pl = mixture(Fn.softmax(res, -1), lead_s, cond, jj); PM.append(pm.cpu().numpy()); PL.append(pl.cpu().numpy())
        net.train(); return np.concatenate(P), np.concatenate(Lo), np.concatenate(Le), np.concatenate(PM), np.concatenate(PL)
    best, best_state, curve = 9e9, None, []
    t_start = time.time()
    for ep in range(a.epochs):
        perm = np.random.default_rng(ep).permutation(trn); tot = 0.0
        for b in range(0, len(perm), a.batch):
            j = perm[b:b + a.batch]; jt = torch.from_numpy(j).to(dev)
            res, loss_s, lead_s, gift, cond = run(j)
            l = Fn.cross_entropy(res, gy[jt]); pm = gplay[jt]
            l_loss = (Fn.cross_entropy(loss_s.reshape(-1, 3), gyl[jt].reshape(-1), reduction='none').reshape(-1, 4).mean(1) * pm).mean()
            l_gift = (Fn.cross_entropy(gift, gyg[jt], reduction='none') * pm).mean()
            yl = glead[jt]; ml = yl >= 0
            l_lead = Fn.cross_entropy(lead_s[ml].masked_fill(~gheld[jt][ml], -1e9), yl[ml]) if ml.any() else l * 0
            L_ = l + a.aux * (l_loss + l_gift + l_lead)
            if a.lead_mix:        # tricks after the actual lead, relative to DD after that lead
                mk = ml & (yl >= 0)
                if mk.any():
                    jm = jt[mk]; ylm = yl[mk]; dda = gddl[jm, ylm]; ok = dda >= 0
                    tgt = ((gtricks[jm] - dda).clamp(-3, 3) + 3)[ok]
                    L_ = L_ + Fn.cross_entropy(cond[mk][ok, ylm[ok]], tgt) if ok.any() else L_
            opt.zero_grad(); L_.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            tot += l.item()
        Pv = predict(va)[0]; v = score(Pv, df.iloc[va])['log_loss']; curve.append(round(v, 5))
        log(f'epoch {ep + 1}: train residual loss {tot / nb:.4f}, validation log loss {v:.4f}, {time.time() - t_start:.0f} s')
        if v < best: best, best_state = v, {k: x.detach().clone() for k, x in net.state_dict().items()}
    net.load_state_dict(best_state); torch.save(best_state, os.path.join(od, f'model_{a.tag}.pt'))

    P, Lo, Le, PM, PL = predict(te)
    St = score_table(P, dte, f'neural {a.tag}')
    St = pd.concat([St, score_table(PL, dte, f'lead-weighted DD ({a.tag} lead head)')]
                   + ([score_table(PM, dte, f'neural {a.tag} lead mixture')] if a.lead_mix else []))
    St.to_csv(os.path.join(od, f'scores_{a.tag}.csv'), index=False)
    log('\n' + St.round(4).to_string(index=False))
    mt = dte['test_deal'].values == 1
    ie = imp_errors({f'neural {a.tag}': P[mt], 'lead-weighted DD': PL[mt], **({f'neural {a.tag} lead mixture': PM[mt]} if a.lead_mix else {})}, dte[mt])
    json.dump(ie, open(os.path.join(od, f'imps_{a.tag}.json'), 'w'), indent=1); log('mean IMP error against the actual score (deal test set):', ie)
    made = (dte['tricks'].values >= dte['need'].values)[mt]; cal = []
    for name, Pq in [('direct', P[mt])] + ([('lead mixture', PM[mt])] if a.lead_mix else []):
        pm_ = p_make(Pq, dte['dd'].values[mt], dte['need'].values[mt]); b = np.minimum((pm_ * 10).astype(int), 9)
        for k in range(10): sel = b == k; cal.append(dict(model=name, bin=f'{k / 10:.1f}-{(k + 1) / 10:.1f}', n=int(sel.sum()), predicted=float(pm_[sel].mean()) if sel.any() else None, made=float(made[sel].mean()) if sel.any() else None))
    Cl = pd.DataFrame(cal); Cl.to_csv(os.path.join(od, f'calibration_{a.tag}.csv'), index=False); log('\n' + Cl.round(3).to_string(index=False))
    np.savez_compressed(os.path.join(od, f'pred_{a.tag}.npz'), row=rowid[te], P=P.astype(np.float32), P_mix=PM.astype(np.float32), P_leadDD=PL.astype(np.float32), suit_loss=Lo.astype(np.float32), lead=Le)

    # lead head on the deal test set
    m = (dte['test_deal'].values == 1) & (ylead[te] >= 0)
    yl, Lm, K, H = ylead[te][m], Le[m].astype(np.float32), kill[te][m], held[te][m]
    nk = K.sum(1); pk = (Lm * K).sum(1); found = K[np.arange(len(yl)), yl]
    denom = dte['denom'].values[m]
    def lead_rows(sel, name):
        if sel.sum() < 200: return None
        top = Lm[sel].argmax(1); ys = yl[sel]
        r = dict(tag=a.tag, group=name, n=int(sel.sum()), card_acc=float((top == ys).mean()), suit_acc=float((top // 13 == ys // 13).mean()),
                 card_log_loss=float(-np.mean(np.log(np.clip(Lm[sel][np.arange(sel.sum()), ys], 1e-6, 1)))))
        ks = sel & (nk > 0) & (nk < 13)
        if ks.sum() >= 200:
            r.update(n_kill_boards=int(ks.sum()), found_rate=float(found[ks].mean()), predicted_rate=float(pk[ks].mean()),
                     random_rate=float((nk[ks] / H[ks].sum(1)).mean()), brier_kill=float(np.mean((pk[ks] - found[ks]) ** 2)),
                     brier_kill_random=float(np.mean((nk[ks] / H[ks].sum(1) - found[ks]) ** 2)))
        return r
    rows = [lead_rows(np.ones(len(yl), bool), 'all')]
    for dn in ['NT', 'major', 'minor']: rows.append(lead_rows(denom == dn, f'denom={dn}'))
    for lo, hi, nm in [(1, 1, '1'), (2, 2, '2'), (3, 4, '3-4'), (5, 7, '5-7'), (8, 12, '8-12')]:
        for dn in ['NT', 'trump']:
            sel = ((denom == 'NT') if dn == 'NT' else (denom != 'NT')) & (nk >= lo) & (nk <= hi)
            rows.append(lead_rows(sel, f'{dn} killing cards={nm}'))
    Ld = pd.DataFrame([r for r in rows if r]); Ld.to_csv(os.path.join(od, f'lead_{a.tag}.csv'), index=False)
    log('\n' + Ld.round(3).to_string(index=False))

    checks = dict(tag=a.tag, auction=a.auction, plan=a.plan, lead_mix=a.lead_mix, cx=a.cx, epochs=a.epochs, d=a.d, layers=a.layers, best_val=float(best), curve=curve,
                  train_rows=int(len(trn)), seconds=round(time.time() - t_start))
    if not a.auction:      # swap two non-trump suits: the prediction must not change
        k = te[:20000]; xs = gS[torch.from_numpy(k).to(dev)].clone()
        strain = df['strain'].values[k]; xs2 = xs.clone()
        for i in range(len(k)):
            others = [si for si in range(4) if SUITS[si] != strain[i]]
            p, q = others[0], others[-1]; xs2[i, [p, q]] = xs[i, [q, p]]
        P1 = predict(k, xs)[0]; P2 = predict(k, xs2)[0]
        checks['swap_max_abs_diff'] = float(np.abs(P1 - P2).max())
        log('suit-swap invariance: max change in any class probability', checks['swap_max_abs_diff'])
    json.dump(checks, open(os.path.join(od, f'checks_{a.tag}.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='suite'); ap.add_argument('--labels', default=None)
    ap.add_argument('--auction', type=int, default=0); ap.add_argument('--tag', default='run')
    ap.add_argument('--baselines', type=int, default=0); ap.add_argument('--max_rows', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--aux', type=float, default=0.3)
    ap.add_argument('--d', type=int, default=192); ap.add_argument('--heads', type=int, default=6)
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--plan', type=int, default=0); ap.add_argument('--lead_mix', type=int, default=0); ap.add_argument('--cx', type=int, default=0)
    main(ap.parse_args())
