#!/bin/bash
# runs the variants of kaggle.json on a private Kaggle GPU notebook, tests the nets here single dummy, stores them privately
set -euo pipefail
export SDS=$PWD/robot/motor PATH=$HOME/venv/bin:$PATH RDD_MSOLVER_THREADS=4; python3 -m pip install -q kaggle 2>&1 | tail -1 || uv pip install -q --python ~/venv/bin/python kaggle
python3 - <<'P'                      # accept the key as a plain token, with quotes or a name in front, or as the older kaggle.json
import json, os, re
t = os.environ['KAGGLE_API_TOKEN'].strip(); os.makedirs(os.path.expanduser('~/.kaggle'), exist_ok=True); m = re.search(r'KGAT_[0-9A-Za-z]+', t)
if m: open(os.path.expanduser('~/.kaggle/access_token'), 'w').write(m[0]); print('key: token, length', len(m[0]))
elif t.startswith('{'): json.dump(json.loads(t), open(os.path.expanduser('~/.kaggle/kaggle.json'), 'w')); print('key: json')
else: print('key: unknown form, length', len(t), 'hex' if re.fullmatch('[0-9a-f]+', t) else 'not hex')
P
unset KAGGLE_API_TOKEN; chmod 600 ~/.kaggle/*
python3 -c "import kaggle; k=kaggle.api; k.authenticate(); open('/tmp/u','w').write(k.config_values['username'])"; U=$(cat /tmp/u); echo "::add-mask::$U"
git clone -q --depth 1 -b bied "https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git" ~/boxes
cp ~/boxes/*.py ~/boxes/pair.pt robot/robot/bieding.py robot/robot/biednet_ben.npz bieden/; cd bieden; S=$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT
get() { python3 -c "import json; j=json.load(open('kaggle.json')); print($1)"; }
mkdir -p ~/uit; F=$(get "j.get('fetch','')"); K=$U/bridge-bidding-learn
if [ -z "$F" ]; then                 # fetch: only collect the nets of the last session, for a run that stopped halfway
D=~/ds; mkdir -p $D ~/kn; cp {rl,engine,hand,pairnet,match,bieding,system,compete,defend,lang,logic,rules,more,more2,stops}.py pair.pt biednet_ben.npz kaggle.json $D/; echo $S > $D/stamp.txt; I=$(get "j.get('init','')"); [ -z "$I" ] || cp ~/boxes/$I $D/init.pt
echo "{\"title\": \"bridge-bidding-private\", \"id\": \"$U/bridge-bidding-private\", \"licenses\": [{\"name\": \"other\"}]}" > $D/dataset-metadata.json
if kaggle datasets status $U/bridge-bidding-private >/dev/null 2>&1; then kaggle datasets version -p $D -m "$S" -q >/dev/null; else kaggle datasets create -p $D -q >/dev/null; fi
sed "s/STAMP/$S/" kaggle_kernel.py > ~/kn/run.py; K=$U/bridge-bidding-learn
echo "{\"id\": \"$K\", \"title\": \"bridge-bidding-learn\", \"code_file\": \"run.py\", \"language\": \"python\", \"kernel_type\": \"script\", \"is_private\": true, \"enable_gpu\": true, \"enable_internet\": false, \"dataset_sources\": [\"$U/bridge-bidding-private\"], \"competition_sources\": [], \"kernel_sources\": []}" > ~/kn/kernel-metadata.json
# a session of an older, stopped run would go on using the weekly GPU hours
if kaggle kernels status $K 2>&1 | grep -qiE 'running|queued'; then kaggle kernels delete -y $K 2>&1 | sed "s/$U/user/g" | tail -1 || true; sleep 20; fi
for try in 1 2 3 4; do
  sleep 60; kaggle kernels push -p ~/kn --accelerator NvidiaTeslaT4 | sed "s/$U/user/g"; sleep 60
  while s=$(kaggle kernels status $K 2>&1 | sed "s/$U/user/g"); echo "$(date -u +%H:%M) $s"; echo "$s" | grep -qiE "running|queued|50[0-9]|429|timed"; do sleep 60; done
  rm -rf ~/uit/*; kaggle kernels output $K -p ~/uit >/dev/null 2>&1 || true; grep -qs "dataset not ready" ~/uit/*.log || break
done
else kaggle kernels output $K -p ~/uit >/dev/null 2>&1 || true; fi
ls ~/uit; N=~/boxes/nets/${F:-$GITHUB_RUN_ID}; mkdir -p $N; cp ~/uit/*.pt ~/uit/*.txt $N/ 2>/dev/null || { tail -c 2500 ~/uit/*.log | sed "s/$U/user/g"; exit 1; }
BAD=0; if grep -l Traceback $N/*.txt; then grep -h -A3 "Error" $N/*.txt | sed "s/$U/user/g" | head -5; echo "training crashed, the last saved nets are still tested"; BAD=1; fi
for f in $N/*.pt; do v=$(basename $f .pt); python3 rl.py play $f $(get "*j['test']") out.pkl 2>&1 | tee -a $N/$v.txt; xz -c out.pkl > $N/$v.pkl.xz; done
tail -n 40 $N/*.txt | tee -a $GITHUB_STEP_SUMMARY
cd ~/boxes; git config user.name bot; git config user.email bot@users.noreply.github.com; git add nets; git commit -qm "learned $GITHUB_RUN_ID"
for i in $(seq 12); do git pull -q --rebase origin bied && git push -q origin bied && exit $BAD; sleep $((RANDOM % 15)); done; exit 1
