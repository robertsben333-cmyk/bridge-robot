#!/bin/bash
# ktoets.sh : versions of the bidding robot against BEN on private Kaggle CPU notebooks. ktoets.json: do = launch (starts them and stops) or collect (fetches, counts and stores privately, on the branch "store" if given, otherwise on "branch")
set -euo pipefail
R=$PWD; J=$R/bieden/ktoets.json; pip install -q kaggle numpy pyyaml 2>&1 | grep -i error || true
get() { python3 -c "import json; j=json.load(open('$J')); print($1)"; }
mkdir -p ~/.kaggle; python3 -c "import os,re; m=re.search(r'KGAT_[0-9A-Za-z]+', os.environ['KAGGLE_API_TOKEN']); open(os.path.expanduser('~/.kaggle/access_token'),'w').write(m[0])"; unset KAGGLE_API_TOKEN; chmod 600 ~/.kaggle/*
python3 -c "import kaggle; k=kaggle.api; k.authenticate(); open('/tmp/u','w').write(k.config_values['username'])"; U=$(cat /tmp/u); echo "::add-mask::$U"; hide() { sed "s/$U/user/g"; }
BR=$(get "j['branch']"); ST=$(get "j.get('store', j['branch'])"); git clone -q --filter=blob:none "https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git" ~/data; cd ~/data; git checkout -q "$BR"; NET=$(get "j['net']"); N=$(get "j['sessions']"); M=$(get "len(j['variants'])")
if [ "$(get "j['do']")" = launch ]; then
  mkdir -p ~/v; git archive HEAD "$NET" | tar x -C ~/v
  for v in $(seq 0 $((M-1))); do mkdir -p ~/v/v$v; git archive "$(get "j['variants'][$v]['ref']")" robot | tar x -C ~/v/v$v; rm -rf ~/v/v$v/robot/page ~/v/v$v/robot/ddgen*; done
  D=~/ds; mkdir -p $D; tar czf $D/robot.bin -C ~/v .; cp $J $D/job.json; echo $GITHUB_RUN_ID > $D/stamp.txt; DS=$U/bridge-toets-private
  echo "{\"title\": \"bridge-toets-private\", \"id\": \"$DS\", \"licenses\": [{\"name\": \"other\"}]}" > $D/dataset-metadata.json
  if kaggle datasets status $DS >/dev/null 2>&1; then kaggle datasets version -p $D -m "$GITHUB_RUN_ID" -q >/dev/null; else kaggle datasets create -p $D -q >/dev/null; fi
  sleep 45; for i in $(seq 20); do [ "$(kaggle datasets status $DS 2>/dev/null)" = ready ] && break; sleep 10; done; sleep 20
  for k in $(seq 0 $((N-1))); do
    W=~/kn$k; mkdir -p $W; sed "s/STAMP/$GITHUB_RUN_ID/; s/PART/$k/" $R/bieden/ktoets_kernel.py > $W/run.py
    echo "{\"id\": \"$U/bridge-toets-$k\", \"title\": \"bridge-toets-$k\", \"code_file\": \"run.py\", \"language\": \"python\", \"kernel_type\": \"script\", \"is_private\": true, \"enable_gpu\": false, \"enable_internet\": false, \"dataset_sources\": [\"$DS\"], \"competition_sources\": [], \"kernel_sources\": []}" > $W/kernel-metadata.json
    kaggle kernels push -p $W 2>&1 | hide; sleep 3
  done
  sleep 90; for k in $(seq 0 $((N-1))); do kaggle kernels status $U/bridge-toets-$k 2>&1 | hide; done
else
  mkdir -p ~/o; for k in $(seq 0 $((N-1))); do kaggle kernels status $U/bridge-toets-$k 2>&1 | hide; mkdir -p ~/o$k; kaggle kernels output $U/bridge-toets-$k -p ~/o$k >/dev/null 2>&1 || true; grep -hoE 'cores [0-9]+|done [a-z_0-9]+ \[[-0-9, ]+\] [0-9]+ s|dataset not ready|[A-Za-z]+Error' ~/o$k/*.log | head -9 || true; [ ! -f ~/o$k/part$k.tgz ] || tar xzf ~/o$k/part$k.tgz -C ~/o; done
  ls ~/o/uit/*.pt >/dev/null; pip install -q torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu; cd ~/o/uit; python3 ~/data/robot/duel.py -d ~/o/uit $(get "' '.join(v['name'] for v in j['variants'])") 2>&1 | tee report.txt; grep -hv ' s$' *.log > errors.txt || true; rm -f *.log
  cd ~/data; git checkout -q "$ST"; O=toets/k$GITHUB_RUN_NUMBER; mkdir -p $O; cp ~/o/uit/* $J $O/; git config user.name bot; git config user.email bot@users.noreply.github.com; git add toets; git commit -qm "test k$GITHUB_RUN_NUMBER"; for i in 1 2 3; do git pull -q --rebase origin "$ST" && git push -q origin "$ST" && break; sleep 5; done
fi
