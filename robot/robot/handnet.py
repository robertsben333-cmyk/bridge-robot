"""HandNet: wat een speler ziet (eigen hand, dummy, bieding, gespeelde kaarten) -> wie heeft welke verborgen kaart, welke kaart
wordt gespeeld, hoeveel slagen maakt de leider. Zetels t.o.v. de leider: 0 leider, 1 uitkomer, 2 dummy, 3 partner van de uitkomer."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from numba import njit
NTOK=564+35+3+2+2+3+4+4+4+13+14+208+676+208+208+52+16*13+1; ML=300
@njit(cache=True)
def features(own,play,auc,meta,P,V,tok,mask0,cnt):
    """tok (B,ML) tokens (NTOK-1 = leeg); mask0 (B,52): 9 = al bekend of gespeeld, anders bitmasker van zetels die de kaart nog kunnen hebben"""
    B=len(own); pad=NTOK-1
    for b in range(B):
        n=0; o=own[b]; p=P[b]; v=V[b]; tr=4
        for i in range(ML): tok[b,i]=pad
        for i in range(40):
            if auc[b,i]<0: break
            tok[b,n]=auc[b,i]; n+=1
        off=564; bid=meta[b,0]; st=bid%5; trump=3-st if st<4 else -1   # C D H S N -> kleurindex S0 H1 D2 C3
        tok[b,n]=off+bid; n+=1; off+=35
        tok[b,n]=off+meta[b,1]; n+=1; off+=3
        tok[b,n]=off+meta[b,2]; n+=1; off+=2
        tok[b,n]=off+meta[b,3]; n+=1; off+=2
        tok[b,n]=off+meta[b,4]; n+=1; off+=3
        tok[b,n]=off+meta[b,5]; n+=1; off+=4
        tok[b,n]=off+v; n+=1; off+=4
        tok[b,n]=off+p%4; n+=1; off+=4
        tok[b,n]=off+min(p//4,12); n+=1; off+=13
        o_won=off; off+=14; o_known=off; off+=208; o_ct=off; off+=676; o_kind=off; off+=208; o_pos=off; off+=208; o_cur=off; off+=52; o_led=off
        voids=np.zeros((4,4),np.int8); played=np.zeros(52,np.int8); won=0; led=-1; bs=-1; bc=-1
        for q in range(p):
            c=play[b,q]; s=o[c]; su=c//13; t=q//4; played[c]=1
            if q%4==0: led=su; bs=s; bc=c; kind=0; tok[b,n]=o_led+(s*4+su)*13+t; n+=1
            else:
                kind=1 if su==led else (3 if su==trump else 2)
                if su!=led: voids[s,led]=1
                if (su==bc//13 and c%13<bc%13) or (su==trump and bc//13!=trump): bs=s; bc=c
            tok[b,n]=o_ct+c*13+t; n+=1; tok[b,n]=o_kind+kind*52+c; n+=1; tok[b,n]=o_pos+(q%4)*52+c; n+=1
            if q>=p//4*4: tok[b,n]=o_cur+c; n+=1
            if q%4==3 and bs%2==0: won+=1
        tok[b,n]=o_won+won; n+=1
        for c in range(52):
            s=o[c]; kn=s==v or (p>=1 and s==2)
            if kn or played[c]: tok[b,n]=o_known+s*52+c; n+=1; mask0[b,c]=0
            else:
                m=0
                for x in range(4):
                    if x!=v and not(p>=1 and x==2) and not voids[x,c//13]: m|=1<<x
                mask0[b,c]=m
        for x in range(4): cnt[b,x]=0
        for c in range(52):
            if mask0[b,c]: cnt[b,o[c]]+=1
HCP=np.array([4,3,2,1]+[0]*9)
class HandNet(nn.Module):
    def __init__(s,d=768,L=3,k=256,dom=0):
        super().__init__(); s.cfg=(d,L,k) if not dom else (d,L,k,dom); s.dom=dom   # dom 1: een extra token NTOK zegt 'hier bood Ben'
        s.emb=nn.EmbeddingBag(NTOK+dom,d,mode='sum',padding_idx=NTOK-1); nn.init.normal_(s.emb.weight,0,.05)
        s.bl=nn.ModuleList([nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Linear(d,d)) for _ in range(L)]); s.ln=nn.LayerNorm(d)
        s.pol=nn.Linear(d,52); s.vh=nn.Linear(d,k); s.vc=nn.Embedding(53,k); s.vo=nn.Sequential(nn.GELU(),nn.Linear(k,k),nn.GELU(),nn.Linear(k,14))
        s.hh=nn.Linear(d,k); s.hc=nn.Embedding(52,k); s.hr=nn.Linear(52+16+4+4+4+4,k); s.ho=nn.Sequential(nn.GELU(),nn.Linear(k,k),nn.GELU(),nn.Linear(k,4)); s.hb=nn.Linear(d,208)
    def enc(s,tok):
        h=s.emb(tok)
        for b in s.bl: h=h+b(h)
        return s.ln(h)
    def value(s,h,card): return s.vo(s.vh(h)+s.vc(card))
def running(own,mask,cnt):
    """per kaart (B,52,84): eigenaars van hogere verborgen kaarten in de kleur, lengtes tot nu toe, vrije plekken, punten, resterend per kleur"""
    B=len(own); hid=mask>0; oh=F.one_hot(own.long().clamp(max=3),4).float()*hid[...,None]                  # (B,52,4)
    pre=torch.cumsum(oh,1)-oh; left=(cnt[:,None].float()-pre)/13
    X=torch.zeros(B,52,84); so=oh.view(B,4,13,4)
    # hogere kaarten van dezelfde kleur, per rang de eigenaar
    tri=torch.tril(torch.ones(13,13),-1)                                                        # rij = kaart, kolom = hogere kaart
    X[:,:,:52]=(so[:,:,None]*tri[None,None,:,:,None]).reshape(B,52,52)
    sl=so.sum(2); csl=torch.cumsum(sl,1)-sl                                                      # volle eerdere kleuren
    full=torch.zeros(B,4,4,4)
    for k in range(4): full[:,k,:k]=sl[:,:k]
    X[:,:,52:68]=full.reshape(B,4,16).repeat_interleave(13,1)/5
    X[:,:,68:72]=left; h=torch.tensor(HCP,dtype=torch.float32).repeat(4)
    ph=torch.cumsum(oh*h[None,:,None],1)-oh*h[None,:,None]; X[:,:,72:76]=ph/10
    rem=hid.view(B,4,13).float().sum(2); X[:,:,76:80]=(rem[:,None]/8).expand(B,52,4)
    idx=torch.cumsum(hid.float(),1)-hid.float(); X[:,:,80]=((hid.sum(1,keepdim=True)-idx)/26)
    X[:,:,81]=(hid.view(B,4,13).flip(2).cumsum(2).flip(2)).reshape(B,52)/8
    return X,left>1e-6
def hand_logits_hid(net,h,X,left,mask):
    """alleen de verborgen kaarten: (aantal,4)"""
    b,c=(mask>0).nonzero(as_tuple=True); bits=torch.stack([(mask[b,c]>>k)&1 for k in range(4)],-1).bool()&left[b,c]
    lg=net.ho(net.hh(h)[b]+net.hc.weight[c]+net.hr(X[b,c]))+net.hb(h).view(len(h),52,4)[b,c]
    return lg.float().masked_fill(~bits,-1e4),b,c
def hand_logits(net,h,X,left,mask):
    B=len(h); bits=torch.stack([(mask>>k)&1 for k in range(4)],-1).bool()&left
    lg=net.ho(net.hh(h)[:,None]+net.hc.weight[None]+net.hr(X))+net.hb(h).view(B,52,4)
    return lg.float().masked_fill(~bits,-1e4)
@torch.inference_mode()
def sample(net,h,mask,cnt,n,gen=None,temp=1.0):
    """n verdelingen voor een positie: own (n,52) (9 waar bekend) en de log-kans"""
    msk=mask[0]; hid=[c for c in range(52) if msk[c]]; k=net.hh(h)+0; hb=net.hb(h).view(52,4).float(); own=np.full((n,52),9,np.int8); lp=torch.zeros(n)
    left=cnt[0].float()[None].repeat(n,1); X=torch.zeros(n,84); sl=torch.zeros(n,4,4); pts=torch.zeros(n,4); rem=torch.tensor([sum(1 for c in hid if c//13==s) for s in range(4)]).float()
    X[:,76:80]=rem/8; T=len(hid); hw=torch.zeros(n,13,4); cs=-1
    # aantal kaarten dat straks nog bij een zetel moet: een zetel met renonce kan de rest van andere kleuren nodig hebben
    need=np.array([[bool((msk[c]>>x)&1) for x in range(4)] for c in hid])
    for i,c in enumerate(hid):
        s=c//13
        if s!=cs: hw=torch.zeros(n,13,4); cs=s
        X[:,:52]=hw.view(n,52); f=sl.clone(); f[:,s:]=0; X[:,52:68]=f.view(n,16)/5; X[:,68:72]=left/13; X[:,72:76]=pts/10; X[:,80]=(T-i)/26; X[:,81]=sum(1 for z in hid[i:] if z//13==s)/8
        lg=(net.ho(k+net.hc.weight[c][None]+net.hr(X)).float()+hb[c])/temp
        ok=torch.tensor(need[i])[None]&(left>0)
        # vooruitkijken: kaarten die alleen bij bepaalde zetels kunnen, moeten daar plek houden
        fut=need[i+1:]
        if len(fut):
            for x in range(4):
                if need[i,x]:
                    oth=int((~fut[:,x]).sum()); cap=left.clone(); cap[:,x]-=1
                    only=torch.tensor([(fut.sum(1)==1)[fut[:,y]].sum() for y in range(4)]).float(); ok[:,x]&=(cap>=only[None]).all(1)
                    can=torch.tensor([fut[:,y].sum() for y in range(4)]).float(); ok[:,x]&=(cap<=can[None]).all(1)
        lg=lg.masked_fill(~ok,-1e4); p=F.softmax(lg,-1); o=torch.multinomial(p+1e-12*ok,1,generator=gen)[:,0]
        lp+=torch.log(p[torch.arange(n),o]+1e-12); own[:,c]=o.numpy(); left[torch.arange(n),o]-=1; hw[torch.arange(n),c%13,o]=1; sl[torch.arange(n),s,o]+=1
        if c%13<4: pts[torch.arange(n),o]+=4-c%13
    return own,lp
