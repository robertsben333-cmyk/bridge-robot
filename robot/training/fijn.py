"""HandNet bijleren op Ben's bieden, half om half met de menselijke tafels. python fijn.py uren"""
import sys; H=float(sys.argv[1]); from train import *
b_=np.load('/root/rb/bentafels.npz'); bo,bp,ba,bm,bi=(b_[k] for k in('own','play','auc','meta','i')); BV=np.where(bi//2%50==0)[0]; BT=np.where(bi//2%50!=0)[0]
def bbatch(J,r,p=None):
    n=len(J); p=np.where(r.random(n)<.15,0,np.minimum((r.random(n)**1.15*47).astype(np.int64),44)) if p is None else np.full(n,p); s=np.zeros(n,np.int64);lg=np.zeros((n,52),np.bool_)
    for q in np.unique(p):
        k=p==q; mv=np.zeros(k.sum(),np.int64); l=np.zeros((k.sum(),52),np.bool_); stand(bo[J[k]],bp[J[k]],int(q),bm[J[k]][:,0],mv,l); s[k]=mv
    tok=np.empty((n,ML),np.int32);m=np.zeros((n,52),np.int8);c=np.zeros((n,4),np.int64); features(bo[J],bp[J],ba[J],bm[J],p,np.where(s==2,0,s),tok,m,c); L=int((tok!=NTOK-1).sum(1).max())
    tok=np.concatenate([tok[:,:L],np.full((n,1),NTOK,np.int32)],1); return [torch.from_numpy(x) for x in(tok,m,c,bo[J])]
from standje import stand
def hl(net,b):
    tok,m,c,o=b
    with torch.autocast('cpu',dtype=torch.bfloat16): h=net.enc(tok)
    X,left=running(o,m,c)
    with torch.autocast('cpu',dtype=torch.bfloat16): L,bb,cc=hand_logits_hid(net,h,X,left,m)
    return F.cross_entropy(L,o[bb,cc].long(),reduction='sum')/len(tok)
if __name__=='__main__':
    d=torch.load('/root/rb/handnet_v1.pt',weights_only=False); net=HandNet(*d['cfg'],dom=1); sd=d['sd']; e=net.emb.weight.data; e[:NTOK]=sd['emb.weight']; e[NTOK]=0; sd['emb.weight']=e.clone(); net.load_state_dict(sd)
    VH=[batch(np.sort(np.random.default_rng(5).choice(va,1024*6,replace=False))[i::6],np.random.default_rng(i)) for i in range(6)]; VBn={p:[bbatch(BV[:3000][i::3],np.random.default_rng(i),p) for i in range(3)] for p in(0,1,8,20)}
    def val(n):
        n.eval()
        with torch.no_grad(): r={p:round(np.mean([hl(n,b).item() for b in v]),3) for p,v in VBn.items()}; h=np.mean([[x.item() for x in losses(n,b)] for b in VH],0).round(4)
        n.train(); return r,h
    print('Ben-spellen',len(BT),'vooraf',val(net),flush=True); opt=torch.optim.AdamW(net.parameters(),4e-4,weight_decay=.01,betas=(.9,.98)); ema={k:v.detach().clone() for k,v in net.state_dict().items()}; t0=time.time();st=0
    while (el:=(time.time()-t0)/3600)<H:
        for g in opt.param_groups: g['lr']=4e-4*min(1,(st+1)/200)*(.5*(1+np.cos(np.pi*el/H))*.97+.03)
        lh,lp,lv,_=losses(net,batch(tr[rng.integers(0,len(tr),768)],rng)); l=lh*.15+lp+.5*lv+.15*hl(net,bbatch(BT[rng.integers(0,len(BT),768)],rng)); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); st+=1
        with torch.no_grad():
            dc=min(.998,st/(st+50))
            for k,v in net.state_dict().items(): ema[k].mul_(dc).add_(v,alpha=1-dc)
        if st%500==0:
            cur={k:v.clone() for k,v in net.state_dict().items()}; net.load_state_dict(ema); print(st,round(el,2),val(net),flush=True); torch.save(dict(sd=ema,cfg=(*d['cfg'],1),step=st),'/root/rb/handnet_v2.tmp'); os.replace('/root/rb/handnet_v2.tmp','/root/rb/handnet_v2.pt'); net.load_state_dict(cur)
