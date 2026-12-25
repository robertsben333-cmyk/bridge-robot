#!/bin/bash
# proef.sh play PART | store: an experiment with the bidding robot, described in proef.json: {"branch": .., "jobs": [{"name": .., "script": .., "env": {..}}]}
# The robot comes from the private repository. Results leave the machine encrypted only; the log shows numbers.
set -euo pipefail
export OMP_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; R=$PWD; J=$R/bieden/proef.json; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
get() { python3 -c "import json; j=json.load(open('$J')); print($1)"; }
BR=$(get "j['branch']"); git clone -q --filter=blob:none --single-branch -b "$BR" "$U" ~/data; mkdir -p ~/uit
if [ "$1" = play ]; then
  for v in $(seq 0 $(($(get "len(j['jobs'])")-1))); do
    NAME=$(get "j['jobs'][$v]['name']"); S=$(get "j['jobs'][$v]['script']"); E=$(get "' '.join(f'{a}={b}' for a,b in j['jobs'][$v].get('env',{}).items())")
    for w in 0 1 2 3; do k=$(($2*4+w)); (env $E python ~/data/robot/$S $k ~/uit/$NAME.$(printf %02d $k).pt > ~/uit/$NAME.$k.log 2>&1) & done; wait
    tail -qn 1 ~/uit/$NAME.*.log | grep -E '^[0-9]+ [0-9]+ [0-9]+ s$' || { echo "$NAME failed"; grep -hoE '^[A-Za-z]+Error' ~/uit/$NAME.*.log || true; }
  done
  cd ~/uit; tar cz * | openssl enc -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -out $R/part$2.enc
else
  D=~/data/proef/$GITHUB_RUN_NUMBER; mkdir -p $D; cd ~/uit; for f in $R/part*.enc; do openssl enc -d -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -in $f | tar xz; done
  cat *.log | grep -v ' s$' > $D/errors.txt || true; rm -f *.log; tar cJf $D/results.tar.xz *; cp $J $D/; cd ~/data; git config user.name bot; git config user.email bot@users.noreply.github.com; git add proef; git commit -qm "experiment $GITHUB_RUN_NUMBER"
  for i in 1 2 3; do git pull -q --rebase origin "$BR" && git push -q origin "$BR" && break; sleep 5; done
fi
