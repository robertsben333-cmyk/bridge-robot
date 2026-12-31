#!/bin/bash
# train.sh NUMBER: one training of train.json on this machine; the result goes only to the private repository, the log shows numbers
set -euo pipefail
export PATH=$HOME/venv/bin:$PATH; J=$PWD/bieden/train.json; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"; get() { python3 -c "import json; j=json.load(open('$J')); x=j['jobs'][$1]; print($2)"; }
BR=$(get $1 "j['branch']"); N=$(get $1 "x['name']"); K=$(get $1 "x['kind']"); git clone -q --filter=blob:none --no-checkout -b "$BR" "$U" ~/data; cd ~/data; git show "$(get $1 "j['ref']"):bidnets2/train.py" > ~/train.py
if [ $K = own ]; then git show "$(get $1 "j['ref']"):bidnets2/own.pt.xz" > ~/d.pt.xz; else git fetch -q --depth 1 --filter=blob:none origin claude/project-thread-ls7yov; git show FETCH_HEAD:v3/gpu/people.pt.xz > ~/d.pt.xz; fi
xz -d ~/d.pt.xz; mkdir ~/out; python -W ignore ~/train.py $K ~/d.pt ~/out/$N $(get $1 "x['minutes']") $(get $1 "x['args']") 2>&1 | grep -E '^[0-9]+ (weights|min)|^END|Error' | tee ~/out/$N.log
git config user.name bot; git config user.email bot@users.noreply.github.com
for i in 1 2 3 4 5 6 7 8; do git fetch -q origin "$BR"; git read-tree FETCH_HEAD; for f in ~/out/*; do git update-index --add --cacheinfo 100644,$(git hash-object -w "$f"),$(get $1 "j['out']")/$(basename "$f"); done; C=$(git commit-tree $(git write-tree --missing-ok) -p FETCH_HEAD -m "Net learned: $N [skip ci]"); git push -q origin $C:"$BR" && exit 0; sleep $((RANDOM % 15 + 3)); done; exit 1
