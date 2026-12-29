#!/bin/bash
# kgpu.sh: one session on a private Kaggle GPU notebook (bridge-gpu-0), described in kgpu.json: ref and paths of the private repository, command, minutes (hard end). Public log: numbers and states only
set -euo pipefail
R=$PWD; J=$R/bieden/kgpu.json; pip install -q kaggle 2>&1 | grep -i error || true
get() { python3 -c "import json; j=json.load(open('$J')); print($1)"; }
mkdir -p ~/.kaggle; python3 -c "import os,re; m=re.search(r'KGAT_[0-9A-Za-z]+', os.environ['KAGGLE_API_TOKEN']); open(os.path.expanduser('~/.kaggle/access_token'),'w').write(m[0])"; unset KAGGLE_API_TOKEN; chmod 600 ~/.kaggle/*
python3 -c "import kaggle; k=kaggle.api; k.authenticate(); open('/tmp/u','w').write(k.config_values['username'])"; U=$(cat /tmp/u); echo "::add-mask::$U"; hide() { sed "s/$U/user/g"; }
K=$U/bridge-gpu-0; DS=$U/bridge-gpu-data; STAMP=$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT; NAME=$(get "j['job']"); [[ "$NAME" =~ ^[a-z0-9-]+$ ]]; REF=$(get "j['ref']"); ST=$(get "j['store']")
state() { kaggle kernels status $K 2>&1 | hide || true; }; busy() { grep -qiE 'running|queued|50[0-9]|429|timed|connection'; }
state | grep -qiE 'running|queued' && { echo "a GPU session is still running"; exit 1; }
URL="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"; 
D=~/ds; mkdir -p $D ~/b ~/kn; git clone -q --filter=blob:none --no-checkout "$URL" ~/data; git -C ~/data fetch -q origin "$REF"; git -C ~/data archive FETCH_HEAD $(get "' '.join(j['paths'])") | tar x -C ~/b
find ~/b -name '*.xz.00' | while read f; do cat "${f%.00}".[0-9][0-9] > "${f%.00}"; rm "${f%.00}".[0-9][0-9]; done      # a file above 100 MB comes in pieces
find ~/b -name '*.xz' -exec xz -d {} +
tar czf $D/work.bin -C ~/b .; cp "$J" $D/job.json; echo $STAMP > $D/stamp.txt; ls -la $D | awk '{print $5, $9}'
echo "{\"title\": \"bridge-gpu-data\", \"id\": \"$DS\", \"licenses\": [{\"name\": \"other\"}]}" > $D/dataset-metadata.json
if kaggle datasets status $DS >/dev/null 2>&1; then kaggle datasets version -p $D -m "$STAMP" -q >/dev/null; else kaggle datasets create -p $D -q >/dev/null; fi      # create makes it private: never pass --public
sed "s/STAMP/$STAMP/" $R/bieden/kgpu_kernel.py > ~/kn/run.py
echo "{\"id\": \"$K\", \"title\": \"bridge-gpu-0\", \"code_file\": \"run.py\", \"language\": \"python\", \"kernel_type\": \"script\", \"is_private\": true, \"enable_gpu\": true, \"enable_internet\": false, \"dataset_sources\": [\"$DS\"], \"competition_sources\": [], \"kernel_sources\": []}" > ~/kn/kernel-metadata.json
for try in 1 2 3; do
  sleep 60; for i in $(seq 20); do [ "$(kaggle datasets status $DS 2>/dev/null)" = ready ] && break; sleep 10; done; sleep 20
  kaggle kernels push -p ~/kn --accelerator NvidiaTeslaT4 2>&1 | hide; sleep 45
  if [ $try = 1 ]; then for x in "datasets/view/$DS" "kernels/pull?userName=$U&kernelSlug=bridge-gpu-0" datasets/view/uciml/iris; do echo "seen without a key: $(curl -s -o /dev/null -w '%{http_code}' "https://www.kaggle.com/api/v1/$x")"; done; fi      # 200 only for the last, a public one
  while s=$(state); echo "$(date -u +%H:%M) $s"; echo "$s" | busy; do sleep 45; done
  rm -rf ~/o; mkdir -p ~/o; kaggle kernels output $K -p ~/o >/dev/null 2>&1 || true; grep -qs "dataset not ready" ~/o/*.log || break
done
grep -hoE 'gpus [0-9]+|session [0-9]+ s, ends [][0-9, -]+|cores [0-9]+|[A-Za-z]+Error|no GPU' ~/o/*.log | sort | uniq -c | head || true
[ "$(cat ~/o/stamp.txt 2>/dev/null)" = "$STAMP" ] && [ -f ~/o/out.tgz ] || { echo "no results of this run"; exit 1; }
git config --global user.name bot; git config --global user.email bot@users.noreply.github.com; rm -rf ~/data; git clone -q --filter=blob:none --depth 1 -b "$ST" "$URL" ~/data; cd ~/data; O=v3/gpu/$NAME; mkdir -p $O; tar xzf ~/o/out.tgz -C $O; rm -f $O/*.lock; cp ~/o/*.log $O/session.log; cp "$J" $O/; git add $O; git commit -qm "Kaggle GPU session $NAME"
for i in 1 2 3 4 5; do git pull -q --rebase origin "$ST" && git push -q origin "$ST" && exit 0; sleep $((RANDOM % 20)); done; exit 1
