#!/bin/bash
# feats.sh PART: with "do": "real" every compared call of the test blocks is bid out on the real deal instead (a quarter block a task)
# learning material of this part of the blocks in feats.json, three at a time (a block takes up to 5 GB), stored as one file in the private repository
set -euo pipefail
export PATH=$HOME/venv/bin:$PATH GH_TOKEN=$DATA_TOKEN; J=$PWD/bieden/feats.json; P=$1; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"; get() { python3 -c "import json; j=json.load(open('$J')); print($1)"; }
BR=$(get "j['branch']"); git clone -q --filter=blob:none --no-checkout --depth 1 -b "$BR" "$U" ~/data; mkdir -p ~/w ~/blk ~/out; git -C ~/data archive HEAD $(get "' '.join(j['paths'])") | tar x -C ~/w; cd ~/w
one() { n=$1; python mass/get.py $n $((n + 1)) ~/blk/$n > /dev/null 2>&1 || python mass/get.py $n $((n + 1)) ~/blk/$n > /dev/null 2>&1; ROBOT=$HOME/w/robot OMP_NUM_THREADS=1 python -W ignore v3/feat3.py ~/out ~/blk/$n/b$n.jsonl.gz > ~/out/$n.log 2>&1 && xz -6 ~/out/b$n.pt && grep -oE '[0-9]+ [0-9]+ decisions.*' ~/out/$n.log | sed "s/^/$n: /" || echo "$n failed $(grep -oE '^[A-Za-z]+Error' ~/out/$n.log | tail -1)"; }
real() { IFS=- read n q <<< "$1"; mkdir -p ~/pc; [ -f ~/blk/$n/b$n.jsonl.gz ] || python mass/get.py $n $((n + 1)) ~/blk/$n > /dev/null 2>&1 || python mass/get.py $n $((n + 1)) ~/blk/$n > /dev/null 2>&1; zcat ~/blk/$n/b$n.jsonl.gz | awk -v q=$q 'NR==1 || (NR-2>=250*q && NR-2<250*(q+1))' | gzip > ~/pc/$1.jsonl.gz
  ROBOT=$HOME/w/robot KINDS=$HOME/w/v3/kinds.txt OMP_NUM_THREADS=1 python -W ignore v3/real.py robot/ownnets/g78.pt ~/out/b$1.pt ~/pc/$1.jsonl.gz > ~/out/$1.log 2>&1 && xz -6 ~/out/b$1.pt && echo "$1 done $(date -u +%H:%M)" || echo "$1 failed $(grep -oE '^[A-Za-z]+Error' ~/out/$1.log | tail -1)"; }
export -f one real; F=one; L="j['blocks']"; [ "$(get "j.get('do', '')")" != real ] || { F=real; L="[f'{n}-{q}' for n in j['blocks'] for q in range(4)]"; }
get "'\n'.join(map(str, $L[$P-j.get('first',0)::j['parts']]))" | grep -v "^-" | timeout 130m xargs -P 3 -I{} bash -c "$F {}" || true      # what is ready in time is stored in any case
ls ~/out/*.xz | wc -l; cd ~/data; git config user.name bot; git config user.email bot@users.noreply.github.com; O=v3/gpu/$(get "j.get('out', 'f5')"); tar cf ~/part.tar -C ~/out $(cd ~/out; ls *.xz); rm -rf ~/st; git clone -q --filter=blob:none --no-checkout --depth 1 -b "$BR" "$U" ~/st; cd ~/st
# without checkout: add one file on top of the newest commit
git config user.name bot; git config user.email bot@users.noreply.github.com; B=$(git hash-object -w ~/part.tar)
for i in 1 2 3 4 5 6; do git fetch -q --depth 1 origin "$BR"; git read-tree FETCH_HEAD; git update-index --add --cacheinfo 100644,$B,$O/part$P-$GITHUB_RUN_ID.tar; C=$(git commit-tree $(git write-tree --missing-ok) -p FETCH_HEAD -m "Learning material part $P"); git push -q origin $C:"$BR" && exit 0; sleep $((RANDOM % 15 + 3)); done; exit 1
