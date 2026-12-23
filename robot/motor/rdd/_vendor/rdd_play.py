"""Step C: compare the cards a player can play now, from one side's view, with the play model of step B.

  python rdd_play.py --model OUT/play/model_B_all.pt --labels LABELS --spec spec.json [--n 200] [--weight 1]

spec.json (cards as 'SA', 'HT', ...; hands as PBN suits 'AKQ.JT9.876.5432'; '' for an unknown hand):
  {"hands": {"N": "752.AJ3.Q96.A542", "S": "T9.KT9.AKJT732.9", "E": "", "W": ""},
   "declarer": "S", "contract": "5D", "dbl": 0, "vul": "none", "scoring": "IMPs", "dealer": "N", "auction": "1D P 3D P 5D P P P",
   "played": ["SK", "S2", "S4", "S9"],
   "constraints": {"W": {"hcp": [0, 37], "S": [0, 13]}, "E": {}}}
The two empty hands are dealt at random from the unseen cards, consistent with the cards they already played, the
suits they showed out of, and the constraints on their original 13 cards (hcp, suit lengths).
With --weight 1 every layout is weighted by the chance that the hidden players would have chosen the cards they did
(the policy head of the play model, at each of their past turns). Per legal card of the player to move:
  p_make     weighted chance the contract makes after playing this card (the play model at the next position)
  e_tricks   weighted expected final tricks for declarer
  dd_make    share of layouts where DD makes after this card
Also prints the number of layouts and the effective number after weighting.
"""
import argparse, json, time
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as Fn
from endplay.types import Deal, Denom, Player
from endplay.dds import solve_board
from dd_suite import encode, load_labels, add_suit_bias, SUITS, RANKS, PARTNER, LHO, ORDER
from phase3 import encode_auction, encode_lead, plan_features, N_CALL, L_MAX

PL = {'N': Player.north, 'E': Player.east, 'S': Player.south, 'W': Player.west}
DN = {'S': Denom.spades, 'H': Denom.hearts, 'D': Denom.diamonds, 'C': Denom.clubs, 'N': Denom.nt}
CI = {s + r: si * 13 + ri for si, s in enumerate(SUITS) for ri, r in enumerate(RANKS)}
CARDS = [s + r for s in SUITS for r in RANKS]
HON8, HCPV = 'AKQJT98', {'A': 4, 'K': 3, 'Q': 2, 'J': 1}
NEXT = {'N': 'E', 'E': 'S', 'S': 'W', 'W': 'N'}


def parse_hand(pbn):
    return [s + r for s, part in zip(SUITS, pbn.split('.')) for r in part] if pbn else []

def suit_str(cards, s):
    rk = [c[1] for c in cards if c[0] == s]
    return ''.join(x for x in HON8 if x in rk) + 'x' * sum(1 for x in rk if x not in HON8)

def ckey(c): return c.suit.name[0].upper() + c.rank.name[-1]

def winner(trick, seats, trump):
    led = trick[0][0]
    best = max(range(len(trick)), key=lambda q: (trick[q][0] == trump, trick[q][0] == led, -RANKS.index(trick[q][1])))
    return seats[best]

def history_seats(played, leader, trump):
    """Seat of each played card, declarer's side tricks won is computed later per declarer."""
    seats, lead, out, winners = [], leader, [], []
    for t in range(0, len(played), 4):
        tc = played[t:t + 4]; ss = []
        s = lead
        for _ in tc: ss.append(s); s = NEXT[s]
        seats += ss
        if len(tc) == 4: lead = winner(tc, ss, trump); winners.append(lead)
    to_move = lead if len(played) % 4 == 0 else NEXT[seats[-1]]
    return seats, winners, to_move


class Net(nn.Module):          # identical to play_model.Net
    def __init__(s, din, dc, d, heads, layers, auction):
        super().__init__(); s.auction = auction
        s.suit = nn.Sequential(nn.Linear(din, d), nn.GELU(), nn.Linear(d, d))
        s.ctx = nn.Sequential(nn.Linear(dc, d), nn.GELU(), nn.Linear(d, d))
        s.typ = nn.Parameter(torch.zeros(4, d))
        if auction:
            s.sid = nn.Embedding(5, d); s.call = nn.Embedding(N_CALL, d, padding_idx=0)
            s.seat = nn.Embedding(4, d); s.cpos = nn.Embedding(L_MAX, d)
        s.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, batch_first=True, norm_first=True),
                                     layers, enable_nested_tensor=False)
        s.h_res = nn.Linear(d, 7); s.h_pol = nn.Linear(d, 13)
    def forward(s, xs, xc, ac=None, ase=None):
        B_ = xs.shape[0]; tc = (s.ctx(xc) + s.typ[0]).unsqueeze(1); tsu = s.suit(xs) + s.typ[1]
        seq, mask = [tc, tsu], None
        if s.auction:
            tsu = tsu + s.sid.weight[:4]; seq[1] = tsu
            L = int(max(1, (ac > 0).sum(1).max().item())); ac, ase = ac[:, :L], ase[:, :L]
            bid = (ac >= 4) & (ac <= 38); strain = torch.where(bid, (ac - 4) % 5, torch.zeros_like(ac))
            pos = torch.arange(L).expand(B_, L)
            seq += [s.typ[2].expand(B_, 1, -1), s.call(ac) + s.seat(ase) + s.cpos(pos) + s.typ[3] + s.sid(strain) * bid.unsqueeze(-1)]
            mask = torch.cat([torch.zeros(B_, 6, dtype=torch.bool), ac == 0], 1)
        h = s.tf(torch.cat(seq, 1), src_key_padding_mask=mask)
        return s.h_res(h[:, 0]), s.h_pol(h[:, 1:5]).reshape(B_, 52)


def load_model(path, heads=6, layers=4):
    sd = torch.load(path, map_location='cpu')
    d = sd['typ'].shape[1]; din = sd['suit.0.weight'].shape[1]; dc = sd['ctx.0.weight'].shape[1]
    net = Net(din, dc, d, heads, layers, 'sid.weight' in sd); net.load_state_dict(sd); net.eval()
    return net


def board_rows(layouts, sp):
    """One clean.pkl-style row per full deal (dict seat -> 13 cards)."""
    dec = sp['declarer']; lvl, st = int(sp['contract'][0]), sp['contract'][1].replace('T', 'N'); need = lvl + 6
    vul = sp.get('vul', 'none').lower(); side = 'NS' if dec in 'NS' else 'EW'
    rows = []
    for h in layouts:
        pbn = 'S:' + ' '.join('.'.join(''.join(c[1] for c in sorted(h[s], key=lambda c: RANKS.index(c[1])) if c[0] == su) for su in SUITS) for s in ['S', 'W', 'N', 'E'])
        D = Deal(pbn); D.first = PL[LHO[dec]]; D.trump = DN[st]
        vals = {ckey(c): v for c, v in solve_board(D)}
        lead_dd = {c: 13 - vals[c] for c in h[LHO[dec]] if c in vals}
        r = dict(deal_pbn=pbn, declarer=dec, level=lvl, strain=st, dbl=int(sp.get('dbl', 0)), need=need,
                 dd=13 - max(vals.values()), leads_beating=sum(v < need for v in lead_dd.values()),
                 lead_dd=' '.join(f'{c}:{v}' for c, v in lead_dd.items()), lead=None,
                 nt=int(st == 'N'), denom='NT' if st == 'N' else ('major' if st in 'SH' else 'minor'),
                 scoring_label={'IMPS': 'IMPs', 'MP': 'matchpoints', 'BAM': 'board-a-match'}.get(sp.get('scoring', 'IMPs').upper(), 'IMPs'),
                 decl_vul='vul' if vul in ('both', side.lower(), 'all') else 'not vul',
                 auction=sp.get('auction') or None, dealer=sp.get('dealer', 'N'))
        r['margin'] = r['dd'] - need
        for s in SUITS:
            a, b = suit_str(h[dec], s), suit_str(h[PARTNER[dec]], s)
            hi, lo = sorted([a, b], key=lambda x: (len(x), x), reverse=True); r[f'hold_{s}'] = f'{hi}/{lo}'
        rows.append(r)
    return pd.DataFrame(rows)


def static_features(df, lab):
    df = add_suit_bias(df, lab); S, C = encode(df, lab)
    ylead, kill, held, ddl = encode_lead(df, S)
    Sx, Cx = plan_features(df); S = np.concatenate([S, Sx], 2); C = np.concatenate([C, Cx], 1)
    Lx = np.where(held & (ddl >= 0), (ddl - df['need'].values[:, None]) / 3.0, 0).astype(np.float32)
    S = np.concatenate([S, Lx.reshape(-1, 4, 13)], 2)
    AC, AS = encode_auction(df)
    own = S[:, :, :52].reshape(len(df), 4, 13, 4).argmax(-1).reshape(len(df), 52)
    return S, C, AC, AS, own


def state_inputs(S, C, own, hist, dd, need, won, tp_rel):
    """Same channels as play_model.state for every layout at the position after the cards in hist."""
    n, p = len(S), len(hist); X = np.zeros((n, 4, 52), np.float32)
    ch = np.zeros((4, 52), np.float32)
    for q, c in enumerate(hist):
        i = CI[c]; ch[0, i] = 1; ch[1, i] = (q // 4 + 1) / 13; ch[2, i] = float(q % 4 == 0); ch[3, i] = float(q >= p // 4 * 4)
    X[:] = ch.reshape(4, 4, 13).transpose(1, 0, 2).reshape(4, 52)
    xs = np.concatenate([S, X], 2)
    k = p // 4
    extra = np.stack([np.full(n, k / 13), np.full(n, (p % 4) / 3), np.full(n, won / 13), np.full(n, (k - won) / 13),
                      dd / 13, (dd - need) / 3, np.full(n, float(p == 0))], 1)
    xc = np.concatenate([C, extra, np.eye(4)[np.full(n, tp_rel)]], 1).astype(np.float32)
    return torch.from_numpy(xs.astype(np.float32)), torch.from_numpy(xc)


def sample_layouts(sp, n, rng, max_tries=200000):
    hands = {s: parse_hand(sp['hands'].get(s, '')) for s in 'NESW'}
    hidden = [s for s in 'NESW' if not hands[s]]
    played = sp.get('played', []); dec = sp['declarer']; trump = sp['contract'][1] if sp['contract'][1] in SUITS else None
    seats, _, _ = history_seats(played, LHO[dec], trump)
    by = {s: [c for c, w in zip(played, seats) if w == s] for s in 'NESW'}
    void = {s: set() for s in hidden}
    for t in range(0, len(played), 4):
        tc, ss = played[t:t + 4], seats[t:t + 4]
        for c, w in zip(tc[1:], ss[1:]):
            if w in void and c[0] != tc[0][0]: void[w].add(tc[0][0])
    seen = set(sum((hands[s] for s in 'NESW' if hands[s]), [])) | set(played)
    unknown = [c for c in CARDS if c not in seen]
    need = {s: 13 - len(by[s]) for s in hidden}
    assert len(unknown) == sum(need.values()), 'hands, played cards and hidden hands do not add up to 52'
    cons = sp.get('constraints', {}); out = []
    for _ in range(max_tries):
        if len(out) >= n: break
        a, b = hidden
        forced_b = [c for c in unknown if c[0] in void[a]]; forced_a = [c for c in unknown if c[0] in void[b]]
        free = [c for c in unknown if c[0] not in void[a] and c[0] not in void[b]]
        if len(forced_a) > need[a] or len(forced_b) > need[b]: raise ValueError('voids leave no consistent layout')
        rng.shuffle(free); k = need[a] - len(forced_a)
        h = dict(hands); h[a] = forced_a + free[:k] + by[a]; h[b] = forced_b + free[k:] + by[b]
        ok = True
        for s in hidden:
            c_ = cons.get(s, {})
            hcp = sum(HCPV.get(c[1], 0) for c in h[s])
            if 'hcp' in c_ and not (c_['hcp'][0] <= hcp <= c_['hcp'][1]): ok = False
            for su in SUITS:
                ln = sum(c[0] == su for c in h[s])
                if su in c_ and not (c_[su][0] <= ln <= c_[su][1]): ok = False
        if ok: out.append({s: list(h[s]) for s in 'NESW'})
    return out


def dd_side_to_move(h, sp, hist):
    """DD tricks for the side to move, per legal card, at the position after hist."""
    dec = sp['declarer']; st = sp['contract'][1].replace('T', 'N')
    pbn = 'N:' + ' '.join('.'.join(''.join(c[1] for c in sorted(h[s], key=lambda c: RANKS.index(c[1])) if c[0] == su) for su in SUITS) for s in ['N', 'E', 'S', 'W'])
    D = Deal(pbn); D.first = PL[LHO[dec]]; D.trump = DN[st]
    for c in hist: D.play(c)
    return {ckey(c): t for c, t in solve_board(D)}


def evaluate(sp, net, lab, n=200, weight=1, seed=0, layouts=None, verbose=False):
    """Option table for the player to move. layouts: give full deals to skip sampling (e.g. the real deal)."""
    rng = np.random.default_rng(seed); t0 = time.time()
    dec = sp['declarer']; side = {dec, PARTNER[dec]}; need = int(sp['contract'][0]) + 6
    trump = sp['contract'][1] if sp['contract'][1] in SUITS else None
    rel = {dec: 0, LHO[dec]: 1, PARTNER[dec]: 2, LHO[PARTNER[dec]]: 3}
    hist = sp.get('played', []); p = len(hist)
    seats, winners, mover = history_seats(hist, LHO[dec], trump)
    won = sum(w in side for w in winners); k = len(winners)
    lay = layouts if layouts is not None else sample_layouts(sp, n, rng)
    if not lay: raise ValueError('no layout satisfies the constraints')
    df = board_rows(lay, sp); S, C, AC, AS, own = static_features(df, lab)
    gAC, gAS = torch.from_numpy(AC.astype(np.int64)), torch.from_numpy(AS.astype(np.int64))
    if verbose: print(f'{len(lay)} layouts in {time.time() - t0:.1f}s', flush=True)

    logw = np.zeros(len(lay))
    if weight:                      # chance that the hidden players chose the cards they did
        hidden = [s for s in 'NESW' if not sp['hands'].get(s)] if layouts is None else []
        for q in range(p):
            if seats[q] not in hidden: continue
            sub = hist[:q]; s_, w_, mv = history_seats(sub, LHO[dec], trump); wn = sum(w in side for w in w_)
            dds = []
            for h in lay:
                tm = dd_side_to_move(h, sp, sub); best = max(tm.values()); rem = 13 - len(w_)
                dds.append(wn + (best if mv in side else rem - best))
            xs, xc = state_inputs(S, C, own, sub, np.array(dds, float), need, wn, rel[mv])
            with torch.no_grad(): _, pol = net(xs, xc, gAC, gAS) if net.auction else net(xs, xc)
            played_set = {CI[c] for c in sub}
            legal = np.zeros((len(lay), 52), bool)
            for i in range(len(lay)):
                mine = [CI[c] for c in lay[i][mv] if CI[c] not in played_set]
                if q % 4:
                    led = hist[q // 4 * 4][0]; fol = [m for m in mine if CARDS[m][0] == led]; mine = fol or mine
                legal[i, mine] = True
            pr = Fn.softmax(pol.masked_fill(~torch.from_numpy(legal), -1e9), -1).numpy()[:, CI[hist[q]]]
            logw += np.log(np.clip(pr, 1e-6, 1))
    w = np.exp(logw - logw.max()); w /= w.sum(); ess = 1 / np.sum(w ** 2)

    per = {}; rem = 13 - k
    for i, h in enumerate(lay):
        tm = dd_side_to_move(h, sp, hist)
        for c, t in tm.items(): per.setdefault(c, {})[i] = won + (t if mover in side else rem - t)
    rows = []
    for c, ddi in per.items():
        idx = np.array(sorted(ddi)); dd1 = np.array([ddi[i] for i in idx], float)
        h2 = hist + [c]; s2, w2, mv2 = history_seats(h2, LHO[dec], trump); wn2 = sum(x in side for x in w2)
        xs, xc = state_inputs(S[idx], C[idx], own[idx], h2, dd1, need, wn2, rel[mv2])
        with torch.no_grad(): res, _ = net(xs, xc, gAC[idx], gAS[idx]) if net.auction else net(xs, xc)
        P = Fn.softmax(res, -1).numpy(); cls = dd1[:, None] + np.arange(-3, 4)[None]
        pm = (P * (cls >= need)).sum(1); et = dd1 + P @ np.arange(-3, 4); ww = w[idx] / w[idx].sum()
        rows.append(dict(card=c, p_make=float(ww @ pm), e_tricks=float(ww @ et), dd_make=float(ww @ (dd1 >= need)), layouts=len(idx)))
    R = pd.DataFrame(rows).sort_values('p_make', ascending=False)
    return R, dict(mover=mover, layouts=len(lay), ess=float(ess), seconds=time.time() - t0)


def main(a):
    sp = json.load(open(a.spec)); net = load_model(a.model); lab = load_labels(a.labels)
    R, info = evaluate(sp, net, lab, a.n, a.weight, a.seed, verbose=True)
    print(f"player to move: {info['mover']}; layouts {info['layouts']}, effective after weighting {info['ess']:.0f}; {info['seconds']:.1f}s")
    print(R.round(3).to_string(index=False))
    if a.out_csv: R.to_csv(a.out_csv, index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True); ap.add_argument('--labels', default=None); ap.add_argument('--spec', required=True)
    ap.add_argument('--n', type=int, default=200); ap.add_argument('--weight', type=int, default=1); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out_csv', default='')
    main(ap.parse_args())
