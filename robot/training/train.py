import sys,time,numpy as np,torch,torch.nn.functional as F,json,os
sys.path.insert(0,'/root/rb'); from handnet import *
torch.set_num_threads(2); H=float(sys.argv[1]); out='/root/rb/handnet.pt'; BS=1024
z=np.load('/root/rb/tafels.npz'); own,play,auc,meta,deal,test,src=(z[k] for k in('own','play','auc','meta','deal','test','src'))
val=(deal%100==7)&(test==0); tr=np.where((test==0)&~val)[0]; va=np.where(val)[0]; print('train',len(tr),'val',len(va),flush=True)
rng=np.random.default_rng(0)
def batch(J,r):
    N=meta[J,7]; p=np.minimum((r.random(len(J))**1.15*(N+0.0)).astype(np.int64),44); p=np.where(r.random(len(J))<.06,0,p)
    mv=own[J,play[J,p]]; v=np.where(mv==2,0,mv)                       # de leider beslist voor de dummy
    a=auc[J].copy(); a[r.random(len(J))<.05]=-1
    tok=np.empty((len(J),ML),np.int32);m=np.zeros((len(J),52),np.int8);c=np.zeros((len(J),4),np.int64)
    features(own[J],play[J],a,meta[J].astype(np.int64),p,v,tok,m,c); L=int((tok!=NTOK-1).sum(1).max())
    card=play[J,p]; 
    # legale kaarten van wie aan zet is
    pc=play[J]; done=np.zeros((len(J),53),bool); q=np.arange(52)[None]<p[:,None]; rr,cc=np.where(q); done[rr,pc[rr,cc]]=True; hold=(own[J]==mv[:,None])&~done[:,:52]
    f=p%4>0; led=np.where(f,pc[np.arange(len(J)),p//4*4]//13,-1); same=np.arange(52)[None]//13==led[:,None]; has=(hold&same).any(1); lg=np.where(has[:,None],hold&same,hold)
    t=lambda x:torch.from_numpy(x)
    return t(tok[:,:L]),t(m),t(c),t(own[J]),t(card.astype(np.int64)),t(lg),t(meta[J,6].astype(np.int64))
def losses(net,b):
    tok,m,c,o,card,lg,tricks=b
    with torch.autocast('cpu',dtype=torch.bfloat16):
        h=net.enc(tok); pol=net.pol(h); vv=net.value(h,card)
    X,left=running(o,m,c)
    with torch.autocast('cpu',dtype=torch.bfloat16): L,bb,cc=hand_logits_hid(net,h,X,left,m)
    lh=F.cross_entropy(L,o[bb,cc].long(),reduction='sum')/len(tok)
    lp=F.cross_entropy(pol.float().masked_fill(~lg,-1e4),card); lv=F.cross_entropy(vv.float(),tricks)
    acc=(pol.float().masked_fill(~lg,-1e4).argmax(1)==card).float().mean()
    return lh,lp,lv,acc
if __name__=='__main__':
    net=HandNet(); print('params',sum(p.numel() for p in net.parameters())); opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=.01,betas=(.9,.98)); t0=time.time(); step=0; VB=[batch(np.sort(np.random.default_rng(5).choice(va,1024*12,replace=False))[i::12],np.random.default_rng(i)) for i in range(12)]
    ema={k:v.detach().clone() for k,v in net.state_dict().items()}; R=np.zeros(4)
    while True:
        el=(time.time()-t0)/3600
        if el>H: break
        lr=1e-3*min(1,step/500)*(0.5*(1+np.cos(np.pi*min(1,el/H)))*.97+.03)
        for g in opt.param_groups: g['lr']=lr
        b=batch(tr[rng.integers(0,len(tr),BS)],rng); lh,lp,lv,acc=losses(net,b); l=lh*.15+lp+.5*lv; opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step(); step+=1
        with torch.no_grad():
            d=min(.999,step/(step+100))
            for k,v in net.state_dict().items(): ema[k].mul_(d).add_(v,alpha=1-d)
        R+=[lh.item(),lp.item(),lv.item(),acc.item()]
        if step%1000==0:
            cur={k:v.clone() for k,v in net.state_dict().items()}; net.load_state_dict(ema); net.eval()
            with torch.no_grad(): v=np.mean([[x.item() for x in losses(net,b)] for b in VB],0)
            torch.save(dict(sd=ema,cfg=net.cfg,step=step),out+'.tmp'); os.replace(out+'.tmp',out); net.load_state_dict(cur); net.train()
            print(step,f'{el:.2f}h train',np.round(R/1000,3),'val handen/kaart/slagen/acc',np.round(v,4),flush=True); R[:]=0
