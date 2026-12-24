"""Alle tafels met kaartspel naar compacte tabellen: own (n,52) zetel t.o.v. leider, play (n,52) kaartnummers, auc (n,40) tokens."""
import gzip,json,glob,pickle,sys,hashlib,collections,re
import numpy as np, pandas as pd
from multiprocessing import Pool
SU='SHDC';RK='AKQJT98765432';SEAT='NESW';B='/mnt/user-data/uploads/.bridge/rdd/bench/'
CI={s+r:i*13+j for i,s in enumerate(SU) for j,r in enumerate(RK)}; ST='CDHSN'
TEST=pickle.load(open('/root/kt/testhanden.pkl','rb'))
def nd(p):
    st=SEAT.index(p[0]);hs=p[2:].split(' ');by={SEAT[(st+i)%4]:h for i,h in enumerate(hs)}
    return 'N:'+' '.join('.'.join(''.join(sorted(x,key=RK.index)) for x in by[s].split('.')) for s in SEAT)
def auction_tokens(calls,dealer,di):
    """bod 0..139, pas 140..283, doublet 284..423, redoublet 424..563 (zetel t.o.v. leider); None bij onzin"""
    t=[];last=35;s=(dealer-di)%4
    for c in calls:
        c=c.upper()
        if c in('P','PASS'): t.append(140+last*4+s)
        elif c in('X','D','DBL'): 
            if last==35: return None
            t.append(284+last*4+s)
        elif c in('XX','R','RDBL'):
            if last==35: return None
            t.append(424+last*4+s)
        elif len(c)>=2 and c[0] in '1234567' and c[1] in ST:
            b=(int(c[0])-1)*5+ST.index(c[1])
            if last!=35 and b<=last: return None
            last=b; t.append(b*4+s)
        else: return None
        s=(s+1)%4
    return t,last
def one(deal,dec,lv,st,dbl,vul,sc,play,tricks,calls,dealer):
    di=SEAT.index(dec); own=np.full(52,9,np.int8)
    for i,h in enumerate(deal[2:].split(' ')):
        for s,x in enumerate(h.split('.')):
            for r in x: own[s*13+RK.index(r)]=(i-di)%4
    if (np.bincount(own,minlength=4)[:4]!=13).any(): return None
    tr=SU.find(st); tp=1; pl=[]
    try: pc=[CI[c] for c in play]
    except KeyError: return None
    if len(set(pc))!=len(pc) or not pc: return None
    for t in range(0,len(pc),4):
        tc=pc[t:t+4]
        for q,c in enumerate(tc):
            if own[c]!=(tp+q)%4: return None
        if len(tc)<4: break
        led=tc[0]//13; w=max(range(4),key=lambda q:(tc[q]//13==tr,tc[q]//13==led,-(tc[q]%13))); tp=(tp+w)%4
    a=auction_tokens(calls,SEAT.index(dealer),di) if calls and dealer in SEAT and dealer else None
    want=(lv-1)*5+ST.index(st); tok=a[0] if a and a[1]==want and len(a[0])<=40 else []
    P=np.full(52,-1,np.int8);P[:len(pc)]=pc; A=np.full(40,-1,np.int16);A[:len(tok)]=tok
    dv=vul=='both' or (vul=='ns')==(dec in 'NS') and vul in('ns','ew'); ov=vul=='both' or (vul in('ns','ew') and not dv)
    meta=(want,dbl,int(dv),int(ov),{'M':1,'B':2}.get(sc[:1].upper(),0),(SEAT.index(dealer)-di)%4 if dealer in SEAT and dealer else 0,int(tricks),len(pc))
    h=int(hashlib.md5(deal.encode()).hexdigest()[:12],16)
    return own,P,A,meta,h,(1 if deal in TEST else 0)
def rb(ch):
    out=[]
    for r in ch.itertuples():
        try:
            if r.adjusted not in('','0') or not r.play or not r.tricks.isdigit() or len(r.contract)<2 or not r.contract[0].isdigit() or r.declarer not in SEAT: continue
            st=r.contract[1]; x=one(nd(r.deal_pbn),r.declarer,int(r.contract[0]),st,r.contract.upper().count('X'),r.vul.lower(),r.scoring,r.play.split(),r.tricks,r.auction.split(),r.dealer)
        except Exception: x=None
        if x: out.append(x)
    return pack(out)
def pack(o):
    if not o: return None
    return [np.stack([x[0] for x in o]),np.stack([x[1] for x in o]),np.stack([x[2] for x in o]),np.array([x[3] for x in o],np.int8),np.array([x[4] for x in o],np.int64),np.array([x[5] for x in o],np.int8)]
NUM={14:'A',13:'K',12:'Q',11:'J',10:'T'}
cd=lambda x:x[0]+NUM.get(int(x[1:]),str(int(x[1:])))
V={'NONE':'none','NORTH_SOUTH':'ns','EAST_WEST':'ew','BOTH':'both','ALL':'both','NS':'ns','EW':'ew'}
call=lambda b:{'P':'P','D':'X','R':'XX','X':'X','XX':'XX'}.get(b) or f"{b[1:2]}{b[0]}"
def lb(f):
    out=[]
    try: d=json.load(gzip.open(f))
    except Exception: return None
    m=d.get('meta',{}); bs={str(b['boardNumber']):b for b in d.get('boards',[]) if b.get('hands')}
    for t in d.get('tables',[]):
        try:
            b=bs.get(str(t.get('board')))
            if not b: continue
            full=res=None;pc=[]
            for e in t.get('events',[]):
                p=e.get('payload') or {}
                if e.get('tt')=='FULL' and full is None: full=p
                elif e.get('tt')=='END_GAME': res=p
                elif e.get('tt')=='PLAY_CARD' and p.get('c'): pc.append(p['c'][1:])
            if full is None: continue
            res=res or full.get('orRes'); c=(res or {}).get('cdto') or {}
            if not c.get('level') or c.get('pass')=='t' or res.get('trick') is None: continue
            tr=[y[1:] for x in(full.get('tr') or []) for y in x.split(',')[1:] if len(y)>1]; use=tr if len(tr)>=len(pc) else pc
            s=c['suit']; s='N' if s in('N','NT') else s
            x=one(nd('N:'+' '.join('.'.join(b['hands'][q]) for q in('NORTH','EAST','SOUTH','WEST'))),c['dec'],int(c['level']),s,{'D':1,'R':2}.get(c.get('mod'),0),V.get(b.get('vulnerability'),'none'),str(m.get('calcType')),[cd(z) for z in use],res['trick'],[call(z['bv']) for z in(full.get('bg') or [])],{'NORTH':'N','EAST':'E','SOUTH':'S','WEST':'W'}.get(b.get('dealer'),''))
        except Exception: x=None
        if x: out.append(x)
    return pack(out)
if __name__=='__main__':
    R=[]
    with Pool(2) as P:
        it=pd.read_csv(B+'realbridge/tables.csv.gz',dtype=str,keep_default_na=False,chunksize=40000,usecols=['scoring','dealer','vul','deal_pbn','contract','declarer','auction','tricks','play','adjusted'])
        for i,x in enumerate(P.imap(rb,it)):
            if x: R.append(x)
        n1=sum(len(x[0]) for x in R); print('rb',n1,flush=True)
        for x in P.imap_unordered(lb,glob.glob('/root/kt/lb/**/*.json.gz',recursive=True),chunksize=8):
            if x: R.append(x)
    D=[np.concatenate([x[k] for x in R]) for k in range(6)]; n=len(D[0]); print('alles',n)
    src=np.zeros(n,np.int8);src[n1:]=1
    np.savez('/root/rb/tafels.npz',own=D[0],play=D[1],auc=D[2],meta=D[3],deal=D[4],test=D[5],src=src)
    print('toets',D[5].sum(),'met bieding',(D[2][:,0]>=0).mean(),'spellen',len(np.unique(D[4])),'kaarten',D[3][:,7].mean())
