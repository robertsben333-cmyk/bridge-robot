import cProfile,pstats,os,sys,time
os.environ['OMP_NUM_THREADS']='1'; os.environ['RDD_MSOLVER_THREADS']='1'; sys.path.insert(0,os.getcwd())
import torch; torch.set_num_threads(1)
from bench import varianten as V; from bench.speel import lees; from robot.table import *; from robot.player import *
P=V.speler(sys.argv[1]); R=P.R; G=lees('bench/uit','basis')
def doe(i,meet=True):
    g=G[i]; h=deal(i); H={SEATS[x]:[CARDS[c] for c in h[x]] for x in range(4)}; B=Board(SEATS[i%4],g['vul'],g['calls'],'IMPs','ben'); s=g['BB'][1]; pl=[s[j:j+2] for j in range(0,104,2)]; du=R.PARTNER[B.dec]; seats=R.history_seats(pl,R.LHO[B.dec],B.trump)[0]
    for side in ('leider','tegen'):
        t=time.time(); n=0
        for p in range(0,48):
            mv=seats[p]; decl=mv in(B.dec,du); 
            if decl!=(side=='leider'): continue
            vw=B.dec if decl else mv; n+=1
            t1=time.time(); P.lead(B,H[mv]) if p==0 else P.card(B,{vw:H[vw],du:H[du]},pl[:p])
            if p in (0,4,5,6): print('   p',p,round(time.time()-t1,2))
        print(i,side,n,round(time.time()-t,1),'s')
doe(2000); pr=cProfile.Profile(); pr.enable(); doe(2001); pr.disable(); pstats.Stats(pr).sort_stats('tottime').print_stats(28)
