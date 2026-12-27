#!/bin/bash
# material.sh play PART | store: lets the full robot bid random deals and keeps its decisions, settings in material.json:
#   {"branch": private branch for tools and results, "ref": commit of the robot, "seed": first seed, "secs": seconds per process, "procs": 4, "parts": .., "env": {..}, "out": folder}
# Decisions leave the machine encrypted only; the log shows numbers.
set -euo pipefail
export OMP_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; R=$PWD; J=$R/snel/material.json; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
get() { python -c "import json; j=json.load(open('$J')); print($1)"; }
BR=$(get "j['branch']"); OUT=$(get "j['out']")
if [ "$1" = play ]; then
  git clone -q --filter=blob:none --no-checkout --single-branch -b "$BR" "$U" ~/data; git -C ~/data archive HEAD student | tar x -C ~; REF=$(get "j['ref']"); git -C ~/data fetch -q origin "$REF"; mkdir -p ~/r ~/uit
  git -C ~/data archive "$REF" robot nets/51510287151/0.pt nets/worth nets/pair posttrain/m8 $(get "' '.join(j.get('also', []))") | tar x -C ~/r
  export ROBOT=~/r/robot WORTH=$(ls ~/r/nets/worth/*.pt) PAIR=$(ls ~/r/nets/pair/*.pt) SECS=$(get "j['secs']") $(get "' '.join(f'{a}={b}' for a,b in j['env'].items())")
  P=$(get "j.get('procs', 4)"); for w in $(seq 0 $((P-1))); do k=$(($2*P+w)); python ~/student/teacher.py $(( $(get "j['seed']") + k )) 1000000 ~/uit/m$k.pt > ~/uit/$k.log 2>&1 & done; wait
  tail -qn 1 ~/uit/*.log | grep -E '^[0-9]+ deals' || { grep -hoE '^[A-Za-z]+Error' ~/uit/*.log | sort | uniq -c; exit 1; }
  cd ~/uit; tar c *.pt | xz -T0 | openssl enc -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -out $R/part$2.enc; ls -la $R/part$2.enc
else
  git clone -q --filter=blob:none --no-checkout --depth 1 --single-branch -b "$BR" "$U" ~/data; cd ~/data; git sparse-checkout set --no-cone "/$OUT/"; git checkout -q "$BR"; D=$OUT/$GITHUB_RUN_NUMBER; mkdir -p $D
  for f in $R/part*.enc; do openssl enc -d -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -in $f > $D/$(basename $f .enc).tar.xz; done
  cp $J $D/; git config user.name bot; git config user.email bot@users.noreply.github.com; git add --sparse $D; git commit -qm "material $GITHUB_RUN_NUMBER [skip ci]"; for i in 1 2 3 4; do git push -q origin "HEAD:$BR" && break; sleep 5; git pull -q --rebase origin "$BR"; done; du -sh $D
fi
