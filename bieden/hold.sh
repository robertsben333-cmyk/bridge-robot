#!/bin/bash
# hold.sh play PART | store: bids boards and holds every call against the book. hold.json: branch and commit of the private repository, parts, and per process the arguments of the script.
# Every part runs 4 processes; process w of part p gets number p*4+w. Results leave the machine encrypted only; the log shows numbers.
set -euo pipefail
export OMP_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; R=$PWD; J=$R/bieden/hold.json; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
get() { python3 -c "import json; j=json.load(open('$J')); print($1)"; }
BR=$(get "j['branch']"); git clone -q --filter=blob:none --no-checkout --single-branch -b "$BR" "$U" ~/data; cd ~/data
git sparse-checkout set --no-cone '/*' '!/nets/*' '/nets/51510287151/0.pt' '!/toets' '!/runs' '!/samen' '!/old' '!/proef'; git checkout -q "$(get "j['commit']")"; mkdir -p ~/uit
if [ "$1" = play ]; then
  for w in 0 1 2 3; do k=$(($2*4+w)); S=$(get "j['script']"); E=$(get "' '.join(f'{a}={b}' for a,b in j.get('env',{}).items())"); (env $E PART=$k python -W ignore ~/data/$S $(get "' '.join(str(x) for x in j['kinds'][$2 % len(j['kinds'])])") > ~/uit/$k.log 2>&1 || true) & done; wait
  tail -qn 1 ~/uit/*.log | grep -oE '[0-9]+ boards' || { echo failed; grep -hoE '^[A-Za-z]+Error' ~/uit/*.log || true; }
  cd ~/uit; tar cz * | openssl enc -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -out $R/part$2.enc
else
  git checkout -q "$BR"; D=~/data/hold/runs/$GITHUB_RUN_NUMBER; mkdir -p $D; cd ~/uit; for f in $R/part*.enc; do openssl enc -d -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -in $f | tar xz; done
  cat *.log > $D/log.txt; rm -f *.log; tar cJf $D/results.tar.xz *; cp $J $D/; cd ~/data; git config user.name bot; git config user.email bot@users.noreply.github.com; git add --sparse hold/runs; git commit -qm "Calls against the book, run $GITHUB_RUN_NUMBER"
  for i in 1 2 3; do git pull -q --rebase origin "$BR" && git push -q origin "$BR" && break; sleep 5; done
fi
