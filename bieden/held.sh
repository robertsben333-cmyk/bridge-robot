#!/bin/bash
# held.sh PART: chosen places of stored boards decided by two versions, only where they differ bid to the end (held.json). Results go to the private branch, the log shows numbers only
set -euo pipefail
export PATH=$HOME/venv/bin:$PATH GH_TOKEN=$DATA_TOKEN; J=$PWD/bieden/held.json; P=$1; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"; get() { python3 -c "import json; j=json.load(open('$J')); print($1)"; }
BR=$(get "j['branch']"); git clone -q --filter=blob:none --no-checkout -b "$BR" "$U" ~/data; mkdir -p ~/w ~/blk ~/out; git -C ~/data archive $(get "j['ref']") $(get "' '.join(j['paths'])") | tar x -C ~/w; cd ~/w; export MASS=$HOME/blk OLD_="$(get "j['old']")" NEW_="$(get "j['new']")"; N=$(get "j['parts']"); L=$(get "j['list']")
for b in $(python3 -c "
import json; J=json.load(open('$L')); J=[x for i,x in enumerate(sorted(J,key=lambda x:(x[8],x[2],x[0],x[3]))) if i % $N == $P]; print(*sorted({x[2] for x in J if len(x) < 10}))"); do for i in 1 2 3 4 5; do python mass/get.py $b $((b + 1)) ~/blk > /dev/null 2>&1 && break; sleep $((RANDOM % 40 + 10)); done; done; ls ~/blk | wc -l
python -W ignore v3/final_run.py "$L" ~/out $P $N 2>&1 | grep -E '^[0-9]+ |^(turn|end) ' || true
F=~/out/part$P.json; test -s $F; python3 -c "
import json; n=len([1 for i in range(len(json.load(open('$L')))) if i % $N == $P]); t=len(json.load(open('$F'))['turn']); print(t, 'of', n, 'places'); assert t >= .9 * n, 'incomplete'"; cd ~/data; git config user.name bot; git config user.email bot@users.noreply.github.com; B=$(git hash-object -w $F)
for i in 1 2 3 4 5 6 7 8; do git fetch -q origin "$BR"; git read-tree FETCH_HEAD; git update-index --add --cacheinfo 100644,$B,$(get "j['out']")/part$P.json; C=$(git commit-tree $(git write-tree --missing-ok) -p FETCH_HEAD -m "Held places, part $P"); git push -q origin $C:"$BR" && exit 0; sleep $((RANDOM % 15 + 3)); done; exit 1
