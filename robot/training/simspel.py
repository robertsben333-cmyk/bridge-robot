"""Ben-biedingen (veel*.txt) + gespeelde kaarten uit het patroon van HandNet v1 -> bentafels.npz"""
import sys,random,time; sys.path.insert(0,'/root/rb'); import numpy as np,torch
from data import auction_tokens,SEAT,ST; from handnet import *; from numba import njit
VB=[0,1,2,3,1,2,3,0,2,3,0,1,3,0,1,2]; torch.set_num_threads(2)
d=torch.load('/root/rb/handnet_v1.pt',weights_only=False); net=HandNet(*d['cfg']); net.load_state_dict(d['sd']); net.eval()
O,A,M,I=[],[],[],[]
for f in('/root/rb/veel0.txt','/root/rb/veel1.txt'):
    for l in open(f):
        x=l.split()
        if len(x)<5 or not l.endswith('\n'): continue
        i=int(x[0]);c=x[1:]; last=None;first={}
        for k,b in enumerate(c):
            if b[0] in '1234567': w=(i%4+k)%4; last=(b,w); first.setdefault((w%2,b[1]),w)
        if last is None: continue
        di=first[last[1]%2,last[0][1]]; t=auction_tokens(c,i%4,di)
        if t is None or len(t[0])>40: continue
        r=random.Random(i); q=list(range(52)); r.shuffle(q); own=np.empty(52,np.int8)
        for a in range(4): own[q[a*13:a*13+13]]=(a-di)%4
        k=max(n for n,b in enumerate(c) if b[0] in '1234567'); dbl=2 if 'XX' in c[k:] else 1 if 'X' in c[k:] else 0; v=VB[i%16]; nsv,ewv=v in(1,3),v in(2,3); dv,ov=(nsv,ewv) if di%2==0 else (ewv,nsv)
        tok=np.full(40,-1,np.int16);tok[:len(t[0])]=t[0]; O.append(own);A.append(tok);M.append((t[1],dbl,int(dv),int(ov),0,(i%4-di)%4,0,48));I.append(i)
O,A,M,I=np.stack(O),np.stack(A),np.array(M,np.int64),np.array(I); n=len(O); print('spellen',n,flush=True); PL=np.full((n,52),-1,np.int8)
@njit(cache=True)
def stand(own,play,q,bid,mv,legal):
    for b in range(len(own)):
        st=bid[b]%5; tr=3-st if st<4 else -1; s=1
        for t in range(q//4):
            k=0;c0=play[b,4*t];best=c0
            for x in range(1,4):
                c=play[b,4*t+x]
                if (c//13==best//13 and c%13<best%13) or (c//13==tr and best//13!=tr): best=c;k=x
            s=(s+k)%4
        s=(s+q%4)%4; mv[b]=s; led=play[b,q//4*4]//13 if q%4 else -1; has=False
        for c in range(52): legal[b,c]=own[b,c]==s
        for x in range(q): legal[b,play[b,x]]=False
        if led>=0:
            for c in range(led*13,led*13+13): has|=legal[b,c]
            if has:
                for c in range(52):
                    if c//13!=led: legal[b,c]=False
t0=time.time(); g=torch.Generator().manual_seed(1); B=2048
with torch.inference_mode():
    for s in range(0,n,B):
        sl=slice(s,min(n,s+B)); m=sl.stop-s; pl=PL[sl]
        for q in range(48):
            mv=np.zeros(m,np.int64);lg=np.zeros((m,52),np.bool_); stand(O[sl],pl,q,M[sl][:,0],mv,lg)
            tok=np.empty((m,ML),np.int32);k=np.zeros((m,52),np.int8);c=np.zeros((m,4),np.int64); features(O[sl],pl,A[sl],M[sl],np.full(m,q),np.where(mv==2,0,mv),tok,k,c); L=int((tok!=NTOK-1).sum(1).max())
            with torch.autocast('cpu',dtype=torch.bfloat16): p=net.pol(net.enc(torch.from_numpy(tok[:,:L])))
            pr=torch.softmax(p.float().masked_fill(~torch.from_numpy(lg),-1e4),1); pl[:,q]=torch.multinomial(pr,1,generator=g)[:,0].numpy()
        PL[sl]=pl
        if s//B%10==0: print(s,round(time.time()-t0),flush=True)
np.savez('/root/rb/bentafels.npz',own=O,play=PL,auc=A,meta=M,i=I); print('klaar')
