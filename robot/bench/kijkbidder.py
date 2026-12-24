import os,sys,time
os.environ['OMP_NUM_THREADS']='1'
if len(sys.argv)>1: os.environ['X1']='1'
sys.path.insert(0,os.getcwd()); import torch; torch.set_num_threads(1)
from robot.table import *; from bench.speel import lees
ben_env.thread_env(len(sys.argv)>1); M=os.path.abspath('bench/uit'); b=lees(M,'basis'); ben=load_ben('ref',M+'/ben_conf'); T=Table(ben,None)
m=ben.models; bd=m.bidder_model; bd.pred_fun(np.zeros((1,8,bd.model.input_shape[-1] if hasattr(bd,'model') and bd.model else 201),np.float16)) if False else None
from nn.timing import ModelTimer; ModelTimer.enabled=True
rec=[]
for n in ('bidder_model','opponent_model'):
    x=getattr(m,n); f=x.pred_fun_seq
    x.pred_fun_seq=(lambda f,n:lambda z:(rec.append((n,z.shape,str(z.dtype))),f(z))[1])(f,n)
g=b[2000]; t=time.time(); r=T.play(deal(2000),0,g['vul'],g['calls']); print(time.time()-t,''.join(CARDS[x] for _,x in r[1])==g['BB'][1]); print(ModelTimer.get_summary()); print(rec[:20],len(rec)); bd.model.summary(line_length=120)
