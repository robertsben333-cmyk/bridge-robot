#!/bin/bash
# seat.sh PART: two versions decide at the same stored places (seat.json). Results go only to the private repository, the log shows numbers
set -euo pipefail
export PATH=$HOME/venv/bin:$PATH; J=$PWD/bieden/seat.json; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"; get() { python3 -c "import json; j=json.load(open('$J')); print($1)"; }
BR=$(get "j['branch']"); git clone -q --filter=blob:none --no-checkout -b "$BR" "$U" ~/data; cd ~/data; git fetch -q --depth 1 --filter=blob:none origin $(get "j['robot']"); mkdir -p ~/w ~/nets
git archive $(get "j['robot']") robot systems skeleton posttrain/m8 nets/51510287151/0.pt v3/human_seat.py v3/human-test.json.gz models.json | tar x -C ~/w
R=$(get "j['ref']"); git show $R:bidnets2/ownbid.py > ~/w/robot/ownbid.py; git show $R:bidnets2/tests/seat.sh > ~/seat.sh; git show $R:bidnets2/bidnets.py > ~/nets/bidnets.py; git show $R:bidnets2/out/$(get "j['own']").npz > ~/nets/own.npz; git show $R:bidnets2/out/$(get "j['ben']").npz > ~/nets/ben.npz
cd ~/w; bash ~/seat.sh $1 $(get "j['parts']") $(get "j['seconds']"); cd ~/res; tar czf ~/part.tgz *.jsonl; cd ~/data; git config user.name bot; git config user.email bot@users.noreply.github.com; B=$(git hash-object -w ~/part.tgz)
for i in 1 2 3 4 5 6 7 8; do git fetch -q origin "$BR"; git read-tree FETCH_HEAD; git update-index --add --cacheinfo 100644,$B,$(get "j['out']")/part$1.tgz; C=$(git commit-tree $(git write-tree --missing-ok) -p FETCH_HEAD -m "Places decided, part $1 [skip ci]"); git push -q origin $C:"$BR" && exit 0; sleep $((RANDOM % 15 + 3)); done; exit 1
