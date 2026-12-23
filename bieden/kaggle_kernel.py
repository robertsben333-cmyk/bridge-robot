import glob, os, subprocess, sys, json, shutil, time
d = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/stamp.txt', recursive=True)]
assert d and open(d[0] + '/stamp.txt').read().strip() == 'STAMP', 'dataset not ready'
w = '/tmp/bied'; shutil.copytree(d[0], w); os.chdir(w); j = json.load(open('kaggle.json')); subprocess.run('nvidia-smi -L; nproc', shell=True)
import torch; g = max(1, torch.cuda.device_count()); P = []; out = '/kaggle/working/'
for i, v in enumerate(j['variants']):
    v += ',thr=2' + (',init=init.pt' if j.get('init') else ''); P.append(subprocess.Popen([sys.executable, '-u', 'rl.py', 'train', str(j['minutes'] * 60), out + f'{i}.pt', v], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % g)), stdout=open(out + f'{i}.txt', 'w'), stderr=subprocess.STDOUT))
r = [p.wait() for p in P]
for i in range(len(P)): print(open(out + f'{i}.txt').read()[-3000:])
sys.exit(max(map(abs, r)) > 0)
