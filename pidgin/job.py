"""Round K of a match: read the positions of this round from the branch (hand of the player to move, auction, dealer, vulnerability),
let the other robot's bidding net answer them all, and write its calls. Hands and calls only; there is no secret in this job.
python -I job.py PIDGIN_DIR TAG K"""
import sys, os, subprocess, time, io, numpy as np
P, tag, k = sys.argv[1:4]; sys.path[:0] = [P, P + '/scripts', P + '/server']; out = f'ans{k}.npz'
if os.path.exists('stop'): np.savez(out, stop=1); sys.exit()
import torch
_l = torch.load; torch.load = lambda *a, **q: _l(*a, **{**q, 'weights_only': True})                 # nets are data here, never code
from pidgin import load_bidder, engine
from training.bridge.auction import AuctionState
torch.set_num_threads(4); bot = load_bidder(os.environ['MODEL']); t0 = time.time(); z = None
while time.time() - t0 < 1800:
    subprocess.run(['git', 'fetch', '-q', '--depth', '1', 'origin', os.environ['GITHUB_REF_NAME']]); r = subprocess.run(['git', 'show', f'FETCH_HEAD:spel/{tag}/{k}.npz'], capture_output=True)
    if r.returncode == 0: z = np.load(io.BytesIO(r.stdout)); break
    time.sleep(4)
if z is None or not len(z['h']): open('stop', 'w').close(); np.savez(out, stop=1); print('no more rounds'); sys.exit()
H = torch.from_numpy(np.unpackbits(z['h'], axis=1)[:, :52].astype(np.float32)); A = torch.from_numpy(z['a'].astype(np.int64)); d = z['d']; v = z['v']; n = len(H); from emergent.deck import RANKS; J = torch.tensor([13 * s + RANKS.index(c) for s in range(4) for c in 'AKQJT98765432']); G = torch.zeros_like(H); G[:, J] = H; H = G; assert (H.sum(1) == 13).all(); C = np.zeros(n, np.int8); ln = (A >= 0).sum(1); q = []
with torch.no_grad():
    for s in range(0, n, 1024):
        e = min(n, s + 1024); L = torch.tensor([engine.legal_calls(bot, AuctionState.from_calls(A[i, :ln[i]].tolist(), dealer=int(d[i]))) for i in range(s, e)])
        lp = bot.batch_log_probs(H[s:e], A[s:e, :max(1, int(ln[s:e].max()))], torch.from_numpy(d[s:e]).long(), torch.from_numpy(v[s:e, 0]).bool(), torch.from_numpy(v[s:e, 1]).bool(), (torch.from_numpy(d[s:e]).long() + ln[s:e]) % 4, L); C[s:e] = lp.argmax(1).numpy(); q.append(lp.max(1).values.exp())
np.savez(out, c=C); print('round', k, 'positions', n, 'sure', round(float(torch.cat(q).mean()), 3), round(time.time() - t0), 's', getattr(bot, 'info', ''))
