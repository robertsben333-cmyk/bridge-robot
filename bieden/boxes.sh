#!/bin/bash
# boxes.sh play PART PARTS | store: boxes.json = {"branch": private branch, "paths": [..], "out": folder there, "groups": [{"seeds": "0,1", "versions": ["name:A=1,B=2", ..]}]}
set -euo pipefail
export PATH=$HOME/venv/bin:$PATH; R=$PWD; J=$R/bieden/boxes.json; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"; get() { python3 -c "import json; j=json.load(open('$J')); print($1)"; }
BR=$(get "j['branch']"); mkdir -p ~/uit
if [ "$1" = play ]; then
  git clone -q --filter=blob:none --no-checkout --depth 1 -b "$BR" "$U" ~/data; mkdir -p ~/w; git -C ~/data archive HEAD $(get "' '.join(j['paths'])") | tar x -C ~/w; cd ~/w; bad=0; N=$(( $3 * 4 ))
  for g in $(seq 0 $(( $(get "len(j['groups'])") - 1 ))); do mapfile -t V < <(get "'\n'.join(j['groups'][$g]['versions'])"); S=$(get "j['groups'][$g]['seeds']"); P=()
    for c in 0 1 2 3; do python main/boxpart.py $(( $2 * 4 + c )) $N ~/uit "$S" "${V[@]}" > ~/log.$g.$c 2>&1 & P+=($!); done; for p in "${P[@]}"; do wait $p || bad=1; done; done
  grep -hoE '[A-Za-z]+Error' ~/log.* | sort | uniq -c || true; find ~/uit -name '*.json' | wc -l; cd ~/uit; tar cz . | openssl enc -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -out $R/part$2.enc; exit $bad
else
  for f in part*.enc; do openssl enc -d -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -in $f | tar xz -C ~/uit; done; find ~/uit -name '*.json' | wc -l
  git clone -q --filter=blob:none --depth 1 -b "$BR" "$U" ~/data; cd ~/data; O=$(get "j['out']"); mkdir -p $O; cp -r ~/uit/. $O/; git config user.name bot; git config user.email bot@users.noreply.github.com; git add $O; git commit -qm "Bidding contests, practice boards"; for i in 1 2 3 4; do git pull -q --rebase origin "$BR" && git push -q origin "$BR" && exit 0; sleep 9; done; exit 1
fi
