import sys, time, numpy as np, torch; torch.set_num_threads(1)
from engine import *; from hand import show; import system
def deal(rng): o = np.argsort(rng.random(52)) // 13; return [(o == i).astype(np.int8) for i in range(4)]
if __name__ == '__main__':
    a, b = int(sys.argv[1]), int(sys.argv[2]); shared()
    for k in range(a, b):
        r = np.random.default_rng(k); h = deal(r); v = (k // 4 % 2, k // 8 % 2); t = time.time(); A = Auction(k % 4, v, k % 2, system.NODE).bid(h, r)
        print(f'--- {k} dealer {"NESW"[k%4]} vul {v} ours {"NS" if k%2==0 else "EW"} {time.time()-t:.1f}s  {A.contract()}')
        for i in range(4): print('  ', 'NESW'[i], show(h[i]), int((h[i].reshape(4,13)[:, :4] @ [4,3,2,1]).sum()))
        print('  ', ' '.join(('*' if A.who(i) % 2 == k % 2 else '') + c for i, c in enumerate(A.c)))
        for i, l in enumerate(A.log):
            if l['src'] in 'SAC' : print('      ', 'NESW'[A.who(i)], A.c[i], l['src'], l['note'])
