import glob, os, subprocess, sys, tarfile, time, json
T0 = time.time(); d = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/stamp.txt', recursive=True) if open(p).read().strip() == 'STAMP']
assert d, 'dataset not ready'
w = '/tmp/b'; os.makedirs(w); tarfile.open(d[0] + '/work.bin').extractall(w); j = json.load(open(d[0] + '/job.json')); O = '/kaggle/working/'; open(O + 'stamp.txt', 'w').write('STAMP'); out = '/tmp/uit'; os.makedirs(out); subprocess.run('nvidia-smi -L | cut -d"(" -f1; echo cores $(nproc)', shell=True)
import torch; g = max(1, torch.cuda.device_count()); print('gpus', torch.cuda.device_count(), flush=True); assert torch.cuda.is_available(), 'no GPU'; n = g * j.get('per_gpu', 1); stop = T0 + 60 * j['minutes']      # hard end of the session, also when a run hangs
P = [subprocess.Popen(j['cmd'].format(root=w, out=out, stop=stop - 120, worker=i, workers=n), shell=True, cwd=w, stdout=open(f'{out}/worker{i}.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % g), PYTHONUNBUFFERED='1')) for i in range(n)]
while any(p.poll() is None for p in P) and time.time() < stop: time.sleep(5)
for p in P:
    if p.poll() is None: os.killpg(p.pid, 9)
with tarfile.open(O + 'out.tgz', 'w:gz') as f: f.add(out, '.')
print(f'session {round(time.time() - T0)} s, ends {[p.poll() for p in P]}', flush=True)
