"""bank van beslissingen op toetsspellen: python3 bank.py deel minuten uit.pkl"""
import sys,time,pickle,contextlib,io; sys.path.insert(0,'/root/rb')
import torch; torch.set_num_threads(1)
from robot.player import *
part,minuten,out=int(sys.argv[1]),float(sys.argv[2]),sys.argv[3]; P=Player(n=96,handnet='/root/rb/handnet_v1.pt',seed=part); R=P.R
z=np.load('/root/rb/tafels.npz'); J=np.where((z['test']==1)&(z['meta'][:,7]>=24)&(z['auc'][:,0]>=0))[0]; rng=np.random.default_rng(4); rng.shuffle(J); d=z['deal'][J]; _,u=np.unique(d,return_index=True); J=J[np.sort(u)][part::2]
own,play,auc,meta=(z[k] for k in('own','play','auc','meta')); cap={}
u0=P.utility
def ut(B,T,w): cap.update(T=T,w=w); return u0(B,T,w)
P.utility=ut; t0=time.time(); uit=[]; r=np.random.default_rng(part)
def calls(a):
    o=[]
    for t in a:
        if t<0: break
        o.append(ST_(t))
    return o
def ST_(t):
    if t<140: b=t//4; return f"{b//5+1}{ST[b%5]}"
    return 'P' if t<284 else 'X' if t<424 else 'XX'
for i,j in enumerate(J):
    if time.time()-t0>60*minuten: break
    m=meta[j]; di=0; dl=SEATS[(m[5])%4]; vul={(0,0):'none',(1,0):'NS',(0,1):'EW',(1,1):'both'}[(int(m[2]),int(m[3]))]
    try: B=Board(dl,vul,calls(auc[j]),'IMPs')
    except Exception: continue
    if B.dec!='N' or B.want!=m[0]: continue
    h={SEATS[k]:[CARDS[c] for c in range(52) if own[j][c]==k] for k in range(4)}; pl=[CARDS[c] for c in play[j] if c>=0]
    for p in sorted(r.choice(np.arange(0,min(len(pl),40)),3,replace=False)):
        hist=pl[:p]; mv=R.history_seats(hist,R.LHO[B.dec],B.trump)[2]; v='N' if mv=='S' else mv; P.pool={}; cap.clear()
        try:
            with contextlib.redirect_stdout(io.StringIO()): c,info=P.lead(B,h[mv]) if p==0 else P.card(B,{v:h[v],'S':h['S']},hist)
        except Exception as e: print(j,p,repr(e)[:200],flush=True); continue
        if 'reps' not in info: continue
        real=dds.solve([FP._position(R,h,B.dec,B.strain,B.trump,hist)])[0]; seats,win,_=R.history_seats(hist,R.LHO[B.dec],B.trump); won=sum(x in('N','S') for x in win); rem=13-len(win); decl=mv in 'NS'
        tr=[won+(real[x] if decl else rem-real[x]) for x in info['reps']]; hc=pl[p]; ht=won+(real[hc] if decl else rem-real[hc])
        hum={x:o['human'] for o in info['options'] for x in o['cards']}
        uit.append(dict(j=int(j),p=int(p),decl=decl,rol=B.rel(mv),reps=info['reps'],T=cap['T'].astype(np.float32),w=cap['w'],dd=info.get('DD'),real=tr,mens=ht,hum=[hum[x] for x in info['reps']],pts=B.pts,need=B.need,made=int(m[6]),sec=info['seconds'],nt=B.strain=='N'))
    if i%20==19: pickle.dump(uit,open(out,'wb')); print(i+1,len(uit),round(time.time()-t0),flush=True)
pickle.dump(uit,open(out,'wb')); print('klaar',len(uit))
