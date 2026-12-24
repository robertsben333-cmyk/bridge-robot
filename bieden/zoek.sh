#!/bin/bash
# zoek.sh play PART | count: bids many boards at both tables and sorts the calls and results that look wrong. Settings in zoek.json.
# Rules, nets and the sorter come from the private repository. Boards leave the machine encrypted only; the log shows numbers.
set -euo pipefail
export OMP_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; R=$PWD; J=$R/bieden/zoek.json; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"; BR=claude/project-thread-yemmo4; PARTS=16
get() { python -c "import json; j=json.load(open('$J')); print($1)"; }
git clone -q --filter=blob:none "$U" ~/data; cd ~/data; git checkout -q "$BR"; REF=$(get "j['ref']"); NET=$(get "j['net']"); mkdir -p ~/uit ~/v; git archive "$REF" robot "$NET" | tar x -C ~/v; export RD=$HOME/v/robot
E=$(get "' '.join(f'{a}={b}' for a,b in j['env'].items())"); A=$(get "j['from']"); B=$(get "j['boards']")
if [ "$1" = play ]; then
  for w in 0 1 2 3; do k=$(($2*4+w)); (env $E python $RD/toets.py ~/v/$NET $((A+B*k/PARTS)) $((A+B*(k+1)/PARTS)) ~/uit/$k.pt > ~/uit/$k.log 2>&1 && env $E python search/sift.py ~/uit/$k.pt ~/uit/$k.jsonl >> ~/uit/$k.log 2>&1) & done; wait
  tail -qn 1 ~/uit/*.log | grep -E '^sifted [0-9 ]+ s$' || true; grep -hoE '^[A-Za-z]+Error' ~/uit/*.log || true; ls ~/uit/*.jsonl > /dev/null
  cd ~/uit; tar cz *.jsonl | openssl enc -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -out $R/zoek$2.enc
else
  cd ~/uit; for f in $R/zoek*.enc; do openssl enc -d -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -in $f | tar xz; done
  cd ~/data; O=runs/$GITHUB_RUN_NUMBER; mkdir -p $O; VER=$(get "j['name']") env $E python search/group.py ~/uit $O $(get "j['packs']") $(get "j['per']") > ~/g.log 2>&1 || { grep -hoE '^[A-Za-z]+Error' ~/g.log; exit 1; }
  tail -n 1 ~/g.log; cp $J $O/; cat ~/uit/*.jsonl | gzip -9 > $O/boards.jsonl.gz
  git config user.name bot; git config user.email bot@users.noreply.github.com; git add runs; git commit -qm "search $GITHUB_RUN_NUMBER"; for i in 1 2 3; do git pull -q --rebase origin "$BR" && git push -q origin "$BR" && break; sleep 5; done
fi
