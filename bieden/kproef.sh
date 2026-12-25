#!/bin/bash
# kproef.sh : an experiment on private Kaggle CPU notebooks. kproef.json: do = launch (starts them and stops) or collect (fetches and stores privately), sessions, jobs as in proef.json
set -euo pipefail
R=$PWD; J=$R/bieden/kproef.json; pip install -q kaggle 2>&1 | grep -i error || true
get() { python3 -c "import json; j=json.load(open('$J')); print($1)"; }
mkdir -p ~/.kaggle; python3 -c "import os,re; m=re.search(r'KGAT_[0-9A-Za-z]+', os.environ['KAGGLE_API_TOKEN']); open(os.path.expanduser('~/.kaggle/access_token'),'w').write(m[0])"; unset KAGGLE_API_TOKEN; chmod 600 ~/.kaggle/*
python3 -c "import kaggle; k=kaggle.api; k.authenticate(); open('/tmp/u','w').write(k.config_values['username'])"; U=$(cat /tmp/u); echo "::add-mask::$U"; hide() { sed "s/$U/user/g"; }
BR=$(get "j['branch']"); N=$(get "j['sessions']"); NM=bridge-proef-$(get "j['name']"); git clone -q --filter=blob:none --single-branch -b "$BR" "https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git" ~/data
if [ "$(get "j['do']")" = launch ]; then
  D=~/ds; mkdir -p $D; tar czf $D/robot.bin -C ~/data robot; cp $J $D/job.json; echo $GITHUB_RUN_ID > $D/stamp.txt; DS=$U/bridge-proef-private
  echo "{\"title\": \"bridge-proef-private\", \"id\": \"$DS\", \"licenses\": [{\"name\": \"other\"}]}" > $D/dataset-metadata.json
  if kaggle datasets status $DS >/dev/null 2>&1; then kaggle datasets version -p $D -m "$GITHUB_RUN_ID" -q >/dev/null; else kaggle datasets create -p $D -q >/dev/null; fi
  sleep 45; for i in $(seq 20); do [ "$(kaggle datasets status $DS 2>/dev/null)" = ready ] && break; sleep 10; done; sleep 20
  for k in $(seq 0 $((N-1))); do
    W=~/kn$k; mkdir -p $W; sed "s/STAMP/$GITHUB_RUN_ID/; s/PART/$k/" $R/bieden/kproef_kernel.py > $W/run.py
    echo "{\"id\": \"$U/$NM-$k\", \"title\": \"$NM-$k\", \"code_file\": \"run.py\", \"language\": \"python\", \"kernel_type\": \"script\", \"is_private\": true, \"enable_gpu\": false, \"enable_internet\": false, \"dataset_sources\": [\"$DS\"], \"competition_sources\": [], \"kernel_sources\": []}" > $W/kernel-metadata.json
    kaggle kernels push -p $W 2>&1 | hide; sleep 3
  done
  sleep 90; for k in $(seq 0 $((N-1))); do kaggle kernels status $U/$NM-$k 2>&1 | hide; done
else
  O=~/data/proef/k$GITHUB_RUN_NUMBER; mkdir -p $O ~/uit
  for k in $(seq 0 $((N-1))); do kaggle kernels status $U/$NM-$k 2>&1 | hide; mkdir -p ~/o$k; kaggle kernels output $U/$NM-$k -p ~/o$k >/dev/null 2>&1 || true; grep -hoE 'cores [0-9]+|done \[[0-9, -]+\] [0-9]+ s|dataset not ready|[A-Za-z]+Error' ~/o$k/*.log | head -5 || true; cp ~/o$k/*.pt ~/uit/ 2>/dev/null || true; done
  X=$(get "j.get('run','')")                 # finished parts of a stopped run on GitHub
  if [ -n "$X" ]; then
    mkdir -p ~/x; cd ~/x; for a in $(gh api "repos/$GITHUB_REPOSITORY/actions/runs/$X/artifacts?per_page=100" --jq '.artifacts[].id'); do gh api "repos/$GITHUB_REPOSITORY/actions/artifacts/$a/zip" > a.zip; unzip -qo a.zip; rm a.zip; done
    for f in part*.enc; do openssl enc -d -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -in $f | tar xz -C ~/uit; done; rm -f ~/uit/*.log; echo "parts $(ls part*.enc | wc -l)"
  fi
  ls ~/uit/*.pt >/dev/null; tar cJf $O/results.tar.xz -C ~/uit .; cp $J $O/; cd ~/data; git config user.name bot; git config user.email bot@users.noreply.github.com; git add proef; git commit -qm "experiment k$GITHUB_RUN_NUMBER"
  for i in 1 2 3; do git pull -q --rebase origin "$BR" && git push -q origin "$BR" && break; sleep 5; done
fi
