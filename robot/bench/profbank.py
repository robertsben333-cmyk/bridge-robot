import cProfile,pstats,os,sys,time
os.environ['OMP_NUM_THREADS']='1'; os.environ['RDD_MSOLVER_THREADS']='1'; sys.path.insert(0,os.getcwd())
from bench.bank import werk
pr=cProfile.Profile(); pr.enable(); werk(sys.argv[1],2000,2002,os.path.abspath(sys.argv[2]),0,1); pr.disable(); pstats.Stats(pr).sort_stats('tottime').print_stats(22)
