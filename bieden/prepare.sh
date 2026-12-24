#!/bin/bash
# prepare.sh : positions to learn from, made on private Kaggle CPU notebooks (no GPU, no internet). prepare.json: do = launch (starts them and stops) or collect.
# The code of the second opponent is only downloaded here, never run: it runs in the notebook, in a process of its own that gets hands and calls
set -euo pipefail
R=$PWD; J=$R/bieden/prepare.json; pip install -q kaggle 2>&1 | grep -i error || true
get() { python3 -c "import json; j=json.load(open('$J')); print($1)"; }
mkdir -p ~/.kaggle; python3 -c "import os,re; m=re.search(r'KGAT_[0-9A-Za-z]+', os.environ['KAGGLE_API_TOKEN']); open(os.path.expanduser('~/.kaggle/access_token'),'w').write(m[0])"; unset KAGGLE_API_TOKEN; chmod 600 ~/.kaggle/*
python3 -c "import kaggle; k=kaggle.api; k.authenticate(); open('/tmp/u','w').write(k.config_values['username'])"; U=$(cat /tmp/u); echo "::add-mask::$U"; hide() { sed "s/$U/user/g"; }
git clone -q --filter=blob:none --no-checkout "https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git" ~/data; cd ~/data; N=$(get "j['sessions']")
if [ "$(get "j['do']")" = launch ]; then
  mkdir -p ~/v ~/ds; git archive "$(get "j['ref']")" robot "$(get "j['net']")" $(get "' '.join(j['files'])") | tar x -C ~/v
  git init -q ~/v/pidgin; cd ~/v/pidgin; git fetch -q --depth 1 https://github.com/hsperr/pidgin 332715393f4a32c99bbcdfcedb1c75f9c0b72847; git checkout -q FETCH_HEAD; rm -rf .git
  curl -sSfL -o server/models/pidginv3_1_bid_s20000.pt https://huggingface.co/hsperr/pidgin/resolve/main/pidginv3_1_bid_s20000.pt; sha256sum server/models/*.pt; cd ~
  for v in 3.11 3.12 3.13; do pip download -q endplay==0.5.12 --python-version $v --only-binary=:all: --no-deps -d ~/v/wheels; done
  D=~/ds; tar czf $D/robot.bin -C ~/v .; cp $J $D/job.json; echo $GITHUB_RUN_ID > $D/stamp.txt; DS=$U/bridge-prepare-private
  echo "{\"title\": \"bridge-prepare-private\", \"id\": \"$DS\", \"licenses\": [{\"name\": \"other\"}]}" > $D/dataset-metadata.json
  if kaggle datasets status $DS >/dev/null 2>&1; then kaggle datasets version -p $D -m "$GITHUB_RUN_ID" -q >/dev/null; else kaggle datasets create -p $D -q >/dev/null; fi
  sleep 45; for i in $(seq 20); do [ "$(kaggle datasets status $DS 2>/dev/null)" = ready ] && break; sleep 10; done; sleep 20
  for k in $(seq 0 $((N-1))); do
    W=~/kn$k; mkdir -p $W; sed "s/STAMP/$GITHUB_RUN_ID/; s/PART/$k/" $R/bieden/prepare_kernel.py > $W/run.py
    echo "{\"id\": \"$U/bridge-prepare-$k\", \"title\": \"bridge-prepare-$k\", \"code_file\": \"run.py\", \"language\": \"python\", \"kernel_type\": \"script\", \"is_private\": true, \"enable_gpu\": false, \"enable_internet\": false, \"dataset_sources\": [\"$DS\"], \"competition_sources\": [], \"kernel_sources\": []}" > $W/kernel-metadata.json
    kaggle kernels push -p $W 2>&1 | hide; sleep 3
  done
  sleep 60; for k in $(seq 0 $((N-1))); do kaggle kernels status $U/bridge-prepare-$k 2>&1 | hide; done
else
  O=~/uit; mkdir -p $O
  for k in $(seq 0 $((N-1))); do for i in $(seq 300); do kaggle kernels status $U/bridge-prepare-$k 2>&1 | grep -qiE 'running|queued' || break; sleep 30; done; kaggle kernels status $U/bridge-prepare-$k 2>&1 | hide; mkdir -p ~/o$k; kaggle kernels output $U/bridge-prepare-$k -p ~/o$k >/dev/null 2>&1 || true; cp ~/o$k/*.pt* ~/o$k/*.txt $O/ 2>/dev/null || true; grep -hoE 'cores [0-9]+|done \[[0-9, -]+\] [0-9]+ s|dataset not ready|[A-Za-z]+Error' ~/o$k/*.log | head -5 || true; done
  git show origin/claude/project-thread-sq2q9b:proef/key.txt > ~/key; cp $J $O/; tar c -C $O . | openssl enc -aes-256-cbc -pbkdf2 -pass file:$HOME/key -out $R/prepared.enc; ls -l $O | awk '{s+=$5} END {print s}'
fi
